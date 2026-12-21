"""Orquestrador principal do pipeline LangChain SQL-RAG em 4 camadas.

Arquitetura ('modelo sugere, codigo decide'):
  Camada 1: Guardrail deterministico de escopo e anti-prompt-injection (0 tokens)
  Camada 2: LangChain LCEL Text-to-SQL + Validador AST Read-Only + execucao SQLAlchemy
  Camada 3: Empty-Context Gate (0 linhas ou agregacao NULL => abstencao obrigatoria)
  Camada 4: LangChain LCEL Grounded Synthesis + citacoes auditaveis + trace JSON
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.core.config import Settings, get_settings
from app.core.telemetry import PipelineTrace, configure_logging, log_event
from app.rag.guardrails import (
    CANONICAL_NO_CONTEXT_MESSAGE,
    CANONICAL_OUT_OF_SCOPE_MESSAGE,
    evaluate_question_guardrail,
)
from app.rag.llm_factory import (
    LLMConfigurationError,
    build_chat_model,
    build_fallback_chat_model,
)
from app.rag.prompts import (
    ANSWER_SYNTHESIS_PROMPT,
    DATABASE_SCHEMA_DESCRIPTION,
    SQL_GENERATION_PROMPT,
    SQL_REPAIR_PROMPT,
)
from app.rag.resilience import (
    DEFAULT_CIRCUIT_BREAKER,
    CircuitBreaker,
    TokenBudgetExceededError,
    enforce_token_budget,
    invoke_with_retry_and_fallback,
)
from app.rag.sql_validator import SQLValidationError, ValidatedSQL, validate_readonly_sql
from app.repositories.sales_repository import SalesRepository
from app.schemas.insights import CitationInfo, SalesInsightResponse, TraceInfo


def _has_meaningful_data(rows: list[dict[str, Any]]) -> bool:
    """Verifica se ha pelo menos um valor nao nulo nas linhas recuperadas do banco.

    Evita falso positivo em agregacoes como `SELECT SUM(quantity) ...` sobre filtro vazio,
    que retornam 1 linha contendo apenas `None` (NULL).
    """
    if not rows:
        return False
    return any(any(val is not None for val in row.values()) for row in rows)


class SalesInsightsService:
    """Servico de insights analiticos sobre vendas com RAG estrito e rastreabilidade."""

    def __init__(
        self,
        repository: SalesRepository,
        settings: Settings | None = None,
        *,
        primary_llm: BaseChatModel | None = None,
        fallback_llm: BaseChatModel | None = None,
        primary_provider_name: str | None = None,
        primary_model_name: str | None = None,
        fallback_provider_name: str | None = None,
        fallback_model_name: str | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.repository = repository
        self.settings = settings or get_settings()
        self.logger = configure_logging(self.settings.log_level)

        self._injected_primary_llm = primary_llm
        self._injected_fallback_llm = fallback_llm
        self._primary_provider_name = primary_provider_name or self.settings.llm_provider
        self._primary_model_name = primary_model_name or self.settings.llm_model
        self._fallback_provider_name = fallback_provider_name or self.settings.llm_fallback_provider
        self._fallback_model_name = fallback_model_name or self.settings.llm_fallback_model
        # Em testes com LLM injetado, usa circuito isolado; em producao, circuito compartilhado
        self._circuit_breaker = (
            circuit_breaker
            if circuit_breaker is not None
            else (CircuitBreaker() if primary_llm is not None else DEFAULT_CIRCUIT_BREAKER)
        )

    def _resolve_llms(
        self,
    ) -> tuple[BaseChatModel, str, str, BaseChatModel | None, str, str]:
        """Resolve os modelos LangChain primario e fallback (ou usa os injetados em teste)."""
        if self._injected_primary_llm is not None:
            return (
                self._injected_primary_llm,
                self._primary_provider_name,
                self._primary_model_name,
                self._injected_fallback_llm,
                self._fallback_provider_name,
                self._fallback_model_name,
            )

        primary_llm, p_provider, p_model = build_chat_model(self.settings)
        fallback_tuple = build_fallback_chat_model(self.settings)
        if fallback_tuple is not None:
            fb_llm, fb_provider, fb_model = fallback_tuple
        else:
            fb_llm, fb_provider, fb_model = None, "", ""
        return primary_llm, p_provider, p_model, fb_llm, fb_provider, fb_model

    def _attempt_sql_repair(
        self,
        *,
        question: str,
        failed_sql: str,
        db_error: str,
        primary_llm: BaseChatModel,
        fallback_llm: BaseChatModel | None,
        p_provider: str,
        p_model: str,
        fb_provider: str,
        fb_model: str,
        trace: PipelineTrace,
    ) -> tuple[ValidatedSQL, list[dict[str, Any]]] | None:
        """Executa no maximo 1 tentativa controlada de auto-reparo SQL validado por AST."""
        repair_vars = {
            "dialect": self.settings.sql_dialect_name,
            "schema": DATABASE_SCHEMA_DESCRIPTION,
            "max_rows": self.settings.rag_max_rows,
            "question": question,
            "failed_sql": failed_sql,
            "db_error": db_error[:400],
        }
        primary_repair = SQL_REPAIR_PROMPT | primary_llm | StrOutputParser()
        fallback_repair = (
            (SQL_REPAIR_PROMPT | fallback_llm | StrOutputParser())
            if fallback_llm is not None
            else None
        )
        try:
            with trace.measure("sql_generation_ms"):
                repair_inv = invoke_with_retry_and_fallback(
                    lambda: primary_repair.invoke(repair_vars),
                    primary_provider=p_provider,
                    primary_model=p_model,
                    fallback_fn=(
                        (lambda: fallback_repair.invoke(repair_vars))
                        if fallback_repair is not None
                        else None
                    ),
                    fallback_provider=fb_provider,
                    fallback_model=fb_model,
                    max_retries=1,
                    base_delay_seconds=self.settings.llm_retry_base_delay_seconds,
                    circuit_breaker=self._circuit_breaker,
                )
            trace.fallback_triggered = trace.fallback_triggered or repair_inv.fallback_triggered
            trace.retries_performed += repair_inv.retries_performed

            repaired_validated = validate_readonly_sql(
                str(repair_inv.output), max_rows=self.settings.rag_max_rows
            )
            if repaired_validated.is_out_of_scope or not repaired_validated.sql:
                return None

            with trace.measure("db_execution_ms"):
                repaired_rows = self.repository.execute_readonly_sql(
                    repaired_validated.sql, max_rows=self.settings.rag_max_rows
                )
            return repaired_validated, repaired_rows
        except Exception as repair_exc:
            log_event(
                self.logger,
                "sales_insight_sql_repair_failed",
                level=logging.WARNING,
                error=str(repair_exc),
                trace=trace.to_dict(),
            )
            return None

    def answer_question(self, question: str) -> SalesInsightResponse:
        """Executa o pipeline RAG completo em 4 camadas e retorna resposta auditavel."""
        trace = PipelineTrace()
        min_dt, max_dt = self.repository.get_date_bounds()
        min_str = min_dt.isoformat(sep=" ", timespec="seconds") if min_dt else None
        max_str = max_dt.isoformat(sep=" ", timespec="seconds") if max_dt else None

        # ------------------------------------------------------------------
        # CAMADA 1: Guardrail deterministico de entrada (0 tokens)
        # ------------------------------------------------------------------
        with trace.measure("guardrail_ms"):
            guardrail = evaluate_question_guardrail(question)

        if not guardrail.allowed:
            status = (
                "refused_prompt_injection"
                if guardrail.decision == "prompt_injection"
                else "refused_out_of_scope"
            )
            response = SalesInsightResponse(
                question=question,
                status=status,
                grounded=False,
                answer=guardrail.user_message or CANONICAL_OUT_OF_SCOPE_MESSAGE,
                citations=CitationInfo(
                    data_window_start=min_str,
                    data_window_end=max_str,
                ),
                trace=TraceInfo(**trace.to_dict()),
            )
            log_event(
                self.logger,
                "sales_insight_guardrail_blocked",
                status=status,
                reason=guardrail.reason,
                trace=trace.to_dict(),
            )
            return response

        # Verifica se a base possui dados antes de chamar LLM
        if min_dt is None or max_dt is None:
            return SalesInsightResponse(
                question=question,
                status="refused_no_context",
                grounded=False,
                answer=CANONICAL_NO_CONTEXT_MESSAGE,
                citations=CitationInfo(),
                trace=TraceInfo(**trace.to_dict()),
            )

        # Resolve modelos LangChain (primario + fallback opcional)
        try:
            (
                primary_llm,
                p_provider,
                p_model,
                fallback_llm,
                fb_provider,
                fb_model,
            ) = self._resolve_llms()
        except LLMConfigurationError as exc:
            log_event(
                self.logger,
                "sales_insight_llm_config_error",
                level=logging.ERROR,
                error=str(exc),
                trace=trace.to_dict(),
            )
            return SalesInsightResponse(
                question=question,
                status="error_llm_unavailable",
                grounded=False,
                answer=f"Provedor LLM nao configurado corretamente: {exc}",
                citations=CitationInfo(
                    data_window_start=min_str,
                    data_window_end=max_str,
                ),
                trace=TraceInfo(**trace.to_dict()),
            )

        anchor_dt = (
            max_dt
            if self.settings.date_anchor_mode == "latest_sale"
            else datetime.now().replace(microsecond=0)
        )
        anchor_str = anchor_dt.isoformat(sep=" ", timespec="seconds")
        last_7_days_start = (anchor_dt - timedelta(days=7)).isoformat(sep=" ", timespec="seconds")
        last_30_days_start = (anchor_dt - timedelta(days=30)).isoformat(sep=" ", timespec="seconds")

        # ------------------------------------------------------------------
        # CAMADA 2A: LangChain LCEL Text-to-SQL (com pre-checagem de tokens + retry/fallback)
        # ------------------------------------------------------------------
        sql_prompt_vars = {
            "dialect": self.settings.sql_dialect_name,
            "schema": DATABASE_SCHEMA_DESCRIPTION,
            "min_sale_date": min_str,
            "max_sale_date": anchor_str,
            "last_7_days_start": last_7_days_start,
            "last_30_days_start": last_30_days_start,
            "max_rows": self.settings.rag_max_rows,
            "question": question,
        }

        rendered_sql_prompt = SQL_GENERATION_PROMPT.format(**sql_prompt_vars)
        try:
            sql_prompt_tokens = enforce_token_budget(
                rendered_sql_prompt,
                max_input_tokens=self.settings.llm_max_input_tokens,
            )
            trace.estimated_input_tokens += sql_prompt_tokens
        except TokenBudgetExceededError as exc:
            return SalesInsightResponse(
                question=question,
                status="refused_out_of_scope",
                grounded=False,
                answer=str(exc),
                citations=CitationInfo(data_window_start=min_str, data_window_end=max_str),
                trace=TraceInfo(**trace.to_dict()),
            )

        primary_sql_chain = SQL_GENERATION_PROMPT | primary_llm | StrOutputParser()
        fallback_sql_chain = (
            (SQL_GENERATION_PROMPT | fallback_llm | StrOutputParser())
            if fallback_llm is not None
            else None
        )

        try:
            with trace.measure("sql_generation_ms"):
                sql_inv = invoke_with_retry_and_fallback(
                    lambda: primary_sql_chain.invoke(sql_prompt_vars),
                    primary_provider=p_provider,
                    primary_model=p_model,
                    fallback_fn=(
                        (lambda: fallback_sql_chain.invoke(sql_prompt_vars))
                        if fallback_sql_chain is not None
                        else None
                    ),
                    fallback_provider=fb_provider,
                    fallback_model=fb_model,
                    max_retries=self.settings.llm_max_retries,
                    base_delay_seconds=self.settings.llm_retry_base_delay_seconds,
                    circuit_breaker=self._circuit_breaker,
                )
        except Exception as exc:
            log_event(
                self.logger,
                "sales_insight_sql_llm_error",
                level=logging.ERROR,
                error=str(exc),
                trace=trace.to_dict(),
            )
            return SalesInsightResponse(
                question=question,
                status="error_llm_unavailable",
                grounded=False,
                answer=(
                    "Nao foi possivel consultar o provedor de LLM no momento. "
                    "Verifique a chave de API ou a conectividade configurada no .env."
                ),
                citations=CitationInfo(data_window_start=min_str, data_window_end=max_str),
                trace=TraceInfo(**trace.to_dict()),
            )

        trace.provider_used = sql_inv.provider_used
        trace.model_used = sql_inv.model_used
        trace.fallback_triggered = trace.fallback_triggered or sql_inv.fallback_triggered
        trace.retries_performed += sql_inv.retries_performed

        # ------------------------------------------------------------------
        # CAMADA 2B: Validacao AST Read-Only do SQL gerado pelo LLM
        # ------------------------------------------------------------------
        try:
            validated = validate_readonly_sql(
                str(sql_inv.output), max_rows=self.settings.rag_max_rows
            )
        except SQLValidationError as exc:
            log_event(
                self.logger,
                "sales_insight_sql_validation_blocked",
                level=logging.WARNING,
                error=str(exc),
                raw_sql=str(sql_inv.output)[:300],
                trace=trace.to_dict(),
            )
            return SalesInsightResponse(
                question=question,
                status="refused_out_of_scope",
                grounded=False,
                answer=CANONICAL_OUT_OF_SCOPE_MESSAGE,
                citations=CitationInfo(data_window_start=min_str, data_window_end=max_str),
                trace=TraceInfo(**trace.to_dict()),
            )

        if validated.is_out_of_scope or not validated.sql:
            return SalesInsightResponse(
                question=question,
                status="refused_out_of_scope",
                grounded=False,
                answer=CANONICAL_OUT_OF_SCOPE_MESSAGE,
                citations=CitationInfo(data_window_start=min_str, data_window_end=max_str),
                trace=TraceInfo(**trace.to_dict()),
            )

        # ------------------------------------------------------------------
        # CAMADA 2C: Execucao Read-Only via SQLAlchemy (+ 1 ciclo seguro de SQL Auto-Repair)
        # ------------------------------------------------------------------
        try:
            with trace.measure("db_execution_ms"):
                rows = self.repository.execute_readonly_sql(
                    validated.sql, max_rows=self.settings.rag_max_rows
                )
        except Exception as first_db_exc:
            log_event(
                self.logger,
                "sales_insight_db_execution_repair_attempt",
                level=logging.WARNING,
                sql_query=validated.sql,
                error=str(first_db_exc),
                trace=trace.to_dict(),
            )
            repaired_rows = self._attempt_sql_repair(
                question=question,
                failed_sql=validated.sql,
                db_error=str(first_db_exc),
                primary_llm=primary_llm,
                fallback_llm=fallback_llm,
                p_provider=p_provider,
                p_model=p_model,
                fb_provider=fb_provider,
                fb_model=fb_model,
                trace=trace,
            )
            if repaired_rows is None:
                return SalesInsightResponse(
                    question=question,
                    status="refused_no_context",
                    grounded=False,
                    answer=(
                        "Nao foi possivel recuperar dados validos para essa pergunta no banco. "
                        "Reescreva especificando produtos, clientes, categorias ou periodos."
                    ),
                    citations=CitationInfo(
                        sql_query=validated.sql,
                        retrieved_rows_count=0,
                        data_window_start=min_str,
                        data_window_end=max_str,
                    ),
                    trace=TraceInfo(**trace.to_dict()),
                )
            validated, rows = repaired_rows

        # ------------------------------------------------------------------
        # CAMADA 3: Empty-Context Gate (0 linhas ou agregacao NULL => abstencao)
        # ------------------------------------------------------------------
        if not _has_meaningful_data(rows):
            response = SalesInsightResponse(
                question=question,
                status="refused_no_context",
                grounded=False,
                answer=(
                    f"{CANONICAL_NO_CONTEXT_MESSAGE} "
                    f"(Periodo disponivel na base: {min_str} ate {max_str}.)"
                ),
                citations=CitationInfo(
                    sql_query=validated.sql,
                    retrieved_rows_count=0,
                    data_window_start=min_str,
                    data_window_end=max_str,
                ),
                trace=TraceInfo(**trace.to_dict()),
            )
            log_event(
                self.logger,
                "sales_insight_no_context_abstention",
                sql_query=validated.sql,
                trace=trace.to_dict(),
            )
            return response

        # ------------------------------------------------------------------
        # CAMADA 4: LangChain LCEL Grounded Answer Synthesis
        # ------------------------------------------------------------------
        retrieved_json = json.dumps(rows, ensure_ascii=False, indent=2)
        synthesis_vars = {
            "question": question,
            "sql_query": validated.sql,
            "rows_count": len(rows),
            "retrieved_data": retrieved_json,
            "min_sale_date": min_str,
            "max_sale_date": max_str,
        }

        rendered_synth_prompt = ANSWER_SYNTHESIS_PROMPT.format(**synthesis_vars)
        try:
            synth_tokens = enforce_token_budget(
                rendered_synth_prompt,
                max_input_tokens=self.settings.llm_max_input_tokens,
            )
            trace.estimated_input_tokens += synth_tokens
        except TokenBudgetExceededError:
            # Degradacao graciosa: reduz amostra de linhas para caber no orcamento de tokens
            trimmed_rows = rows[:10]
            synthesis_vars["rows_count"] = len(trimmed_rows)
            synthesis_vars["retrieved_data"] = json.dumps(trimmed_rows, ensure_ascii=False)
            rendered_synth_prompt = ANSWER_SYNTHESIS_PROMPT.format(**synthesis_vars)
            trace.estimated_input_tokens += enforce_token_budget(
                rendered_synth_prompt,
                max_input_tokens=self.settings.llm_max_input_tokens,
            )

        primary_synth_chain = ANSWER_SYNTHESIS_PROMPT | primary_llm | StrOutputParser()
        fallback_synth_chain = (
            (ANSWER_SYNTHESIS_PROMPT | fallback_llm | StrOutputParser())
            if fallback_llm is not None
            else None
        )

        try:
            with trace.measure("synthesis_ms"):
                synth_inv = invoke_with_retry_and_fallback(
                    lambda: primary_synth_chain.invoke(synthesis_vars),
                    primary_provider=p_provider,
                    primary_model=p_model,
                    fallback_fn=(
                        (lambda: fallback_synth_chain.invoke(synthesis_vars))
                        if fallback_synth_chain is not None
                        else None
                    ),
                    fallback_provider=fb_provider,
                    fallback_model=fb_model,
                    max_retries=self.settings.llm_max_retries,
                    base_delay_seconds=self.settings.llm_retry_base_delay_seconds,
                    circuit_breaker=self._circuit_breaker,
                )
        except Exception as exc:
            log_event(
                self.logger,
                "sales_insight_synthesis_llm_error",
                level=logging.ERROR,
                error=str(exc),
                trace=trace.to_dict(),
            )
            return SalesInsightResponse(
                question=question,
                status="error_llm_unavailable",
                grounded=False,
                answer=(
                    "Os dados foram recuperados do banco com sucesso, mas o provedor de LLM "
                    "ficou indisponivel durante a sintese da resposta."
                ),
                citations=CitationInfo(
                    sql_query=validated.sql,
                    retrieved_rows_count=len(rows),
                    data_window_start=min_str,
                    data_window_end=max_str,
                    sample_rows=rows[:5],
                ),
                trace=TraceInfo(**trace.to_dict()),
            )

        trace.provider_used = synth_inv.provider_used
        trace.model_used = synth_inv.model_used
        trace.fallback_triggered = trace.fallback_triggered or synth_inv.fallback_triggered
        trace.retries_performed += synth_inv.retries_performed

        final_response = SalesInsightResponse(
            question=question,
            status="answered",
            grounded=True,
            answer=str(synth_inv.output).strip(),
            citations=CitationInfo(
                sql_query=validated.sql,
                retrieved_rows_count=len(rows),
                data_window_start=min_str,
                data_window_end=max_str,
                sample_rows=rows[:10],
            ),
            trace=TraceInfo(**trace.to_dict()),
        )

        log_event(
            self.logger,
            "sales_insight_answered",
            sql_query=validated.sql,
            rows_count=len(rows),
            trace=trace.to_dict(),
        )
        return final_response
