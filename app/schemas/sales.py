"""Schemas Pydantic v2 para endpoints deterministicos (/top-products e /health)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class TopProductItem(BaseModel):
    """Representa um produto no ranking de mais vendidos."""

    rank: int = Field(..., ge=1, description="Posicao no ranking por quantidade vendida.")
    product_id: int
    sku: str
    name: str
    category: str | None = None
    unit_price: float = Field(..., description="Preco unitario cadastrado no catalogo.")
    total_quantity: int = Field(..., ge=0, description="Soma de unidades vendidas na janela.")
    total_revenue: float = Field(..., ge=0.0, description="Receita total acumulada na janela.")
    sales_count: int = Field(..., ge=0, description="Numero de pedidos/transacoes na janela.")


class TopProductsResponse(BaseModel):
    """Resposta estruturada do endpoint GET /top-products."""

    anchor_mode: Literal["latest_sale", "now"] = Field(
        ...,
        description=(
            "'latest_sale' ancora a janela na ultima data registrada no banco (MAX(sale_date)); "
            "'now' usa a data/hora atual do servidor."
        ),
    )
    window_days: int = Field(..., description="Tamanho da janela analisada em dias.")
    reference_date: datetime = Field(..., description="Data de referencia que encerra a janela.")
    window_start: datetime = Field(..., description="Inicio inclusivo da janela de vendas.")
    window_end: datetime = Field(..., description="Fim inclusivo da janela de vendas.")
    total_returned: int = Field(..., ge=0)
    products: list[TopProductItem]


class HealthResponse(BaseModel):
    """Resposta de diagnostico de saude da API e do banco SQLAlchemy."""

    status: Literal["ok", "degraded"]
    database_dialect: str
    tables: dict[str, int]
    sales_date_range: dict[str, str | None]
    llm_provider: str
    llm_model: str
    fallback_configured: bool
