"""Endpoint de diagnostico de saude da API e da conexao SQLAlchemy."""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.repositories.sales_repository import SalesRepository
from app.schemas.sales import HealthResponse

router = APIRouter(tags=["Observabilidade"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Verifica saude da API, banco SQLAlchemy e provedor LLM",
)
def health_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    """Retorna status da conexao com o banco, contagem das tabelas e janela de datas."""
    repo = SalesRepository(db)
    counts = repo.get_table_counts()
    min_dt, max_dt = repo.get_date_bounds()

    return HealthResponse(
        status="ok" if counts["sales"] > 0 else "degraded",
        database_dialect=repo.dialect_name,
        tables=counts,
        sales_date_range={
            "min_sale_date": min_dt.isoformat(sep=" ", timespec="seconds") if min_dt else None,
            "max_sale_date": max_dt.isoformat(sep=" ", timespec="seconds") if max_dt else None,
        },
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
        fallback_configured=bool(settings.llm_fallback_provider.strip()),
    )
