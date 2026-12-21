"""Schemas Pydantic v2 para o endpoint RAG GET /sales-insights."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

InsightStatus = Literal[
    "answered",
    "refused_out_of_scope",
    "refused_prompt_injection",
    "refused_no_context",
    "error_llm_unavailable",
]


class CitationInfo(BaseModel):
    """Evidencias auditaveis recuperadas diretamente do banco relacional via SQLAlchemy."""

    sql_query: str | None = Field(
        default=None,
        description="Consulta SQL read-only validada e executada no banco via SQLAlchemy.",
    )
    retrieved_rows_count: int = Field(default=0, ge=0)
    data_window_start: str | None = Field(
        default=None, description="Menor sale_date disponivel na base."
    )
    data_window_end: str | None = Field(
        default=None, description="Maior sale_date disponivel na base (ancora temporal)."
    )
    sample_rows: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Amostra das linhas reais recuperadas do banco que fundamentam a resposta.",
    )


class TraceInfo(BaseModel):
    """Telemetria por etapa para observabilidade e FinOps."""

    request_id: str
    guardrail_ms: float = 0.0
    sql_generation_ms: float = 0.0
    db_execution_ms: float = 0.0
    synthesis_ms: float = 0.0
    total_ms: float = 0.0
    estimated_input_tokens: int = 0
    provider_used: str = ""
    model_used: str = ""
    fallback_triggered: bool = False
    retries_performed: int = 0


class SalesInsightResponse(BaseModel):
    """Resposta completa, auditavel e fundamentada do endpoint GET /sales-insights."""

    question: str
    status: InsightStatus
    grounded: bool = Field(
        ...,
        description="True somente quando a resposta foi gerada a partir de dados reais do banco.",
    )
    answer: str
    citations: CitationInfo = Field(default_factory=CitationInfo)
    trace: TraceInfo
