"""Camada de acesso a dados via SQLAlchemy 2.0 (ORM + execucao read-only segura)."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Literal

from sqlalchemy import desc, func, select, text
from sqlalchemy.orm import Session

from app.db.models import Customer, Product, Sale
from app.schemas.sales import TopProductItem, TopProductsResponse


def _serialize_value(value: Any) -> Any:
    """Converte Decimal e datetime para tipos JSON-safe preservando precisao legivel."""
    if isinstance(value, Decimal):
        return round(float(value), 2)
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    return value


class SalesRepository:
    """Encapsula todas as consultas SQLAlchemy sobre products, customers e sales."""

    def __init__(self, db: Session) -> None:
        self.db = db

    @property
    def dialect_name(self) -> str:
        """Retorna o nome do dialeto conectado pelo SQLAlchemy (sqlite, postgresql, etc.)."""
        bind = self.db.get_bind()
        return bind.dialect.name if bind is not None else "unknown"

    def get_table_counts(self) -> dict[str, int]:
        """Retorna contagem de registros das tres tabelas principais."""
        products = self.db.scalar(select(func.count()).select_from(Product)) or 0
        customers = self.db.scalar(select(func.count()).select_from(Customer)) or 0
        sales = self.db.scalar(select(func.count()).select_from(Sale)) or 0
        return {
            "products": int(products),
            "customers": int(customers),
            "sales": int(sales),
        }

    def get_date_bounds(self) -> tuple[datetime | None, datetime | None]:
        """Retorna (MIN(sale_date), MAX(sale_date)) da tabela sales via SQLAlchemy."""
        row = self.db.execute(
            select(func.min(Sale.sale_date), func.max(Sale.sale_date))
        ).one()
        return row[0], row[1]

    def get_top_products(
        self,
        *,
        limit: int = 5,
        days: int = 30,
        anchor_mode: Literal["latest_sale", "now"] = "latest_sale",
    ) -> TopProductsResponse:
        """Retorna os N produtos mais vendidos na janela de 'days' dias.

        Por padrao usa anchor_mode='latest_sale' (MAX(sale_date) = 2025-03-02 no dump),
        evitando retorno vazio em bases historicas ao usar NOW().
        """
        _, max_sale_date = self.get_date_bounds()
        if anchor_mode == "latest_sale" and max_sale_date is not None:
            reference_date = max_sale_date
        else:
            reference_date = datetime.now().replace(microsecond=0)

        window_start = reference_date - timedelta(days=days)
        window_end = reference_date

        total_qty = func.sum(Sale.quantity).label("total_quantity")
        total_rev = func.sum(Sale.total_amount).label("total_revenue")
        sales_cnt = func.count(Sale.id).label("sales_count")

        stmt = (
            select(
                Product.id.label("product_id"),
                Product.sku,
                Product.name,
                Product.category,
                Product.price,
                total_qty,
                total_rev,
                sales_cnt,
            )
            .join(Sale, Sale.product_id == Product.id)
            .where(Sale.sale_date >= window_start, Sale.sale_date <= window_end)
            .group_by(Product.id, Product.sku, Product.name, Product.category, Product.price)
            .order_by(desc(total_qty), desc(total_rev), Product.id.asc())
            .limit(limit)
        )

        rows = self.db.execute(stmt).all()
        items = [
            TopProductItem(
                rank=idx,
                product_id=int(r.product_id),
                sku=str(r.sku),
                name=str(r.name),
                category=r.category,
                unit_price=round(float(r.price or 0.0), 2),
                total_quantity=int(r.total_quantity or 0),
                total_revenue=round(float(r.total_revenue or 0.0), 2),
                sales_count=int(r.sales_count or 0),
            )
            for idx, r in enumerate(rows, start=1)
        ]

        return TopProductsResponse(
            anchor_mode=anchor_mode,
            window_days=days,
            reference_date=reference_date,
            window_start=window_start,
            window_end=window_end,
            total_returned=len(items),
            products=items,
        )

    def execute_readonly_sql(
        self, sql_query: str, *, max_rows: int = 50
    ) -> list[dict[str, Any]]:
        """Executa uma consulta SELECT ja validada em modo estritamente read-only no banco.

        Aplica defesa em profundidade no proprio SGBD (PRAGMA query_only no SQLite
        e SET TRANSACTION READ ONLY no PostgreSQL) alem do validador AST na camada RAG.
        """
        dialect = self.dialect_name
        sqlite_locked = False
        try:
            if dialect == "sqlite":
                self.db.execute(text("PRAGMA query_only = ON"))
                sqlite_locked = True
            elif dialect == "postgresql":
                self.db.execute(text("SET LOCAL TRANSACTION READ ONLY"))

            result = self.db.execute(text(sql_query))
            columns = list(result.keys())
            raw_rows = result.fetchmany(max_rows)
            return [
                {col: _serialize_value(val) for col, val in zip(columns, row, strict=False)}
                for row in raw_rows
            ]
        finally:
            self.db.rollback()
            if sqlite_locked:
                self.db.execute(text("PRAGMA query_only = OFF"))
