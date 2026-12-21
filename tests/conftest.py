"""Fixtures compartilhadas de banco populado com script_dump_banco.txt e TestClient FastAPI."""

from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.db.seed import seed_database
from app.db.session import build_engine, get_db
from app.main import create_app

ROOT_DIR = Path(__file__).resolve().parents[1]
DUMP_FILE = ROOT_DIR / "script_dump_banco.txt"


@pytest.fixture(scope="session")
def test_engine(tmp_path_factory: pytest.TempPathFactory) -> Generator[Engine, None, None]:
    """Cria banco isolado e popula a partir do script_dump_banco.txt real.

    Por padrao usa SQLite temporario para rodar offline em < 2s.
    Se TEST_DATABASE_URL estiver definida (ex.: PostgreSQL), executa contra ela.
    """
    custom_url = os.getenv("TEST_DATABASE_URL", "").strip()
    if custom_url:
        db_url = custom_url
    else:
        db_file = tmp_path_factory.mktemp("sales_test_db") / "test_sales.db"
        db_url = f"sqlite:///{db_file.as_posix()}"

    engine = build_engine(db_url)
    seed_database(target_engine=engine, dump_path=DUMP_FILE)
    yield engine
    engine.dispose()


@pytest.fixture()
def db_session(test_engine: Engine) -> Generator[Session, None, None]:
    """Abre uma sessao SQLAlchemy isolada por teste."""
    testing_session_local = sessionmaker(
        bind=test_engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    session = testing_session_local()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture()
def test_settings(test_engine: Engine) -> Settings:
    """Configuracoes deterministicas para testes (sem delay real de sleep)."""
    return Settings(
        database_url=str(test_engine.url),
        dump_sql_path=str(DUMP_FILE),
        auto_seed_on_startup=False,
        llm_provider="groq",
        llm_model="llama-3.3-70b-versatile",
        llm_max_retries=2,
        llm_retry_base_delay_seconds=0.0,
        rag_max_rows=50,
        llm_max_input_tokens=3000,
        date_anchor_mode="latest_sale",
    )


@pytest.fixture()
def client(db_session: Session) -> Generator[TestClient, None, None]:
    """TestClient FastAPI com dependencia get_db apontando para o banco de teste."""
    app = create_app(auto_seed=False)
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
