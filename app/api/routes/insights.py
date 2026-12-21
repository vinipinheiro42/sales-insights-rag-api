"""Endpoint RAG GET /sales-insights?question={question} usando LangChain + SQLAlchemy."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.rag.service import SalesInsightsService
from app.repositories.sales_repository import SalesRepository
from app.schemas.insights import SalesInsightResponse

router = APIRouter(tags=["Insights com IA (LangChain RAG)"])


def get_insights_service(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SalesInsightsService:
    """Monta o servico RAG injetando repositorio SQLAlchemy e configuracoes."""
    repo = SalesRepository(db)
    return SalesInsightsService(repository=repo, settings=settings)


@router.get(
    "/sales-insights",
    response_model=SalesInsightResponse,
    responses={
        503: {
            "model": SalesInsightResponse,
            "description": "Provedor de LLM nao configurado ou temporariamente indisponivel.",
        }
    },
    summary="Responde perguntas de negocio sobre vendas com LangChain RAG estrito",
    description=(
        "Recebe uma pergunta em linguagem natural "
        "(ex.: 'Qual foi o produto mais vendido na ultima semana?') "
        "e executa um pipeline LangChain LCEL em 4 camadas ('modelo sugere, codigo decide'): "
        "(1) Guardrail de escopo e anti-prompt-injection; "
        "(2) Text-to-SQL validado por AST read-only e executado via SQLAlchemy; "
        "(3) Gate de contexto vazio (abstencao obrigatoria se 0 linhas); "
        "(4) Sintese fundamentada retornando citacoes auditaveis e telemetria por etapa."
    ),
)
def get_sales_insights(
    response: Response,
    question: str = Query(
        ...,
        min_length=1,
        max_length=500,
        description="Pergunta em linguagem natural sobre vendas, produtos ou clientes.",
        examples=["Qual foi o produto mais vendido na ultima semana?"],
    ),
    service: SalesInsightsService = Depends(get_insights_service),
) -> SalesInsightResponse:
    """Processa a pergunta de vendas forcando RAG/grounding sobre o banco relacional."""
    result = service.answer_question(question=question)
    if result.status == "error_llm_unavailable":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result
