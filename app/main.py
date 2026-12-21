"""Entrypoint principal da aplicacao FastAPI — Sales Insights RAG API."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import health, insights, products
from app.core.config import get_settings
from app.core.telemetry import configure_logging, log_event
from app.db.seed import seed_database


def create_app(*, auto_seed: bool | None = None) -> FastAPI:
    """Factory da aplicacao FastAPI para facilitar execucao e testes automatizados."""
    settings = get_settings()
    should_seed = settings.auto_seed_on_startup if auto_seed is None else auto_seed

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger = configure_logging(settings.log_level)
        if should_seed:
            try:
                seed_info = seed_database()
                log_event(logger, "database_startup_ready", **seed_info)
            except Exception as exc:
                log_event(
                    logger,
                    "database_startup_seed_warning",
                    level=logging.WARNING,
                    error=str(exc),
                )
        yield

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "API REST para analise de vendas com **FastAPI**, **SQLAlchemy 2.0** (PostgreSQL 16 "
            "com fallback local em SQLite) e **LangChain LCEL** em modo **SQL-RAG estrito**.\n\n"
            "### Arquitetura em 4 Camadas ('modelo sugere, codigo decide')\n"
            "1. **Guardrail de Entrada:** bloqueia perguntas fora de escopo e "
            "prompt injection em < 1 ms.\n"
            "2. **Text-to-SQL Read-Only:** gera apenas `SELECT` validado via `sqlparse` "
            "e executado no SQLAlchemy.\n"
            "3. **Empty-Context Gate:** se o banco retornar 0 linhas ou `NULL`, "
            "abstencao obrigatoria.\n"
            "4. **Sintese Grounded + Resiliencia:** resposta com citacoes auditaveis, "
            "retry com backoff exponencial + jitter, fallback automatico de provedor "
            "e telemetria JSON por etapa."
        ),
        lifespan=lifespan,
    )

    app.include_router(health.router)
    app.include_router(products.router)
    app.include_router(insights.router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger = configure_logging(settings.log_level)
        log_event(
            logger,
            "unhandled_api_exception",
            level=logging.ERROR,
            path=str(request.url.path),
            error=str(exc),
        )
        return JSONResponse(
            status_code=500,
            content={
                "status": "internal_error",
                "detail": "Erro interno inesperado ao processar a requisicao.",
            },
        )

    @app.get("/", tags=["Observabilidade"], include_in_schema=False)
    def root() -> dict[str, object]:
        return {
            "service": settings.app_name,
            "version": settings.app_version,
            "docs": "/docs",
            "endpoints": [
                "/health",
                "/top-products",
                "/sales-insights?question=Qual%20foi%20o%20produto%20mais%20vendido%20na%20ultima%20semana%3F",
            ],
        }

    return app


app = create_app()
