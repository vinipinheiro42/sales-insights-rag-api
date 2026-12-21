"""Carregador idempotente do script_dump_banco.txt para SQLite ou PostgreSQL via SQLAlchemy."""

from __future__ import annotations

import re
from pathlib import Path

from sqlalchemy import Engine, func, inspect, select, text
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import Base, Sale
from app.db.session import engine as default_engine


def _extract_insert_statements(dump_sql: str) -> list[str]:
    """Extrai exclusivamente os comandos INSERT do script original do desafio."""
    statements: list[str] = []
    for raw_line in dump_sql.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("--"):
            continue
        if line.upper().startswith("INSERT INTO "):
            statements.append(line.rstrip(";"))
    return statements


def seed_database(
    target_engine: Engine | None = None,
    dump_path: str | Path | None = None,
) -> dict[str, int | bool]:
    """Cria tabelas (se ausentes) e popula a partir do script_dump_banco.txt de forma idempotente.

    Mantem o arquivo original intocado e funciona identicamente em PostgreSQL e SQLite.
    """
    settings = get_settings()
    active_engine = target_engine or default_engine
    sql_file = Path(dump_path or settings.dump_sql_path)

    if not sql_file.exists():
        raise FileNotFoundError(
            f"Arquivo de dump SQL nao encontrado em '{sql_file.resolve()}'."
        )

    # Cria as tabelas via metadados SQLAlchemy 2.0 (compativel com PostgreSQL e SQLite)
    Base.metadata.create_all(bind=active_engine)

    with Session(active_engine) as session:
        existing_sales = session.scalar(select(func.count()).select_from(Sale)) or 0
        if existing_sales > 0:
            return {"seeded": False, "sales_count": int(existing_sales)}

        dump_content = sql_file.read_text(encoding="utf-8")
        inserts = _extract_insert_statements(dump_content)

        for stmt in inserts:
            session.execute(text(stmt))

        # Ajusta sequencias no PostgreSQL caso tenha havido insert manual de IDs
        inspector = inspect(active_engine)
        if active_engine.dialect.name == "postgresql":
            for table_name in ("products", "customers", "sales"):
                if inspector.has_table(table_name):
                    session.execute(
                        text(
                            "SELECT setval(pg_get_serial_sequence(:tbl, 'id'), "
                            "COALESCE((SELECT MAX(id) FROM " + table_name + "), 1))"
                        ),
                        {"tbl": table_name},
                    )

        session.commit()
        final_sales = session.scalar(select(func.count()).select_from(Sale)) or 0
        return {"seeded": True, "sales_count": int(final_sales), "statements": len(inserts)}


def adapt_dump_for_sqlite(dump_sql: str) -> str:
    """Utilitario auxiliar que adapta DDL PostgreSQL (SERIAL) para SQLite caso necessario."""
    return re.sub(
        r"\bSERIAL\s+PRIMARY\s+KEY\b",
        "INTEGER PRIMARY KEY AUTOINCREMENT",
        dump_sql,
        flags=re.IGNORECASE,
    )


if __name__ == "__main__":
    result = seed_database()
    print(f"[seed] Resultado: {result}")
