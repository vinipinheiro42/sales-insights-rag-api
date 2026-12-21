"""Endpoint deterministico GET /top-products (SQLAlchemy puro, 0 tokens de LLM)."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.repositories.sales_repository import SalesRepository
from app.schemas.sales import TopProductsResponse

router = APIRouter(tags=["Analytics de Vendas"])


@router.get(
    "/top-products",
    response_model=TopProductsResponse,
    summary="Retorna os 5 produtos mais vendidos no ultimo mes",
    description=(
        "Consulta agregada diretamente via SQLAlchemy 2.0 sobre as tabelas `sales` e `products`. "
        "Como o dump fornecido contem vendas historicas entre 2025-01-05 e 2025-03-02, o modo "
        "padrao `anchor=latest_sale` ancora a janela de 30 dias em `MAX(sale_date)` para nao "
        "retornar lista vazia. Use `anchor=now` para filtrar a partir da data atual do servidor."
    ),
)
def get_top_products(
    limit: int = Query(
        default=5, ge=1, le=50, description="Quantidade maxima de produtos no ranking."
    ),
    days: int = Query(
        default=30,
        ge=1,
        le=365,
        description="Janela retroativa em dias (padrao: 30 dias / ultimo mes).",
    ),
    anchor: Literal["latest_sale", "now"] | None = Query(
        default=None,
        description=(
            "Ancora temporal: 'latest_sale' (MAX(sale_date), padrao) ou 'now' (data atual)."
        ),
    ),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> TopProductsResponse:
    """Retorna os N produtos mais vendidos na janela solicitada."""
    repo = SalesRepository(db)
    effective_anchor = anchor or settings.date_anchor_mode
    return repo.get_top_products(limit=limit, days=days, anchor_mode=effective_anchor)
