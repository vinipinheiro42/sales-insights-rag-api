"""Observabilidade estruturada em JSON e coleta de latencia por etapa do pipeline."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any


class JsonFormatter(logging.Formatter):
    """Formata logs da aplicacao como JSON estruturado para facil ingestao."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload.update(extra_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configura o logger principal com saida JSON estruturada."""
    logger = logging.getLogger("sales_insights_api")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger


def log_event(
    logger: logging.Logger, message: str, level: int = logging.INFO, **fields: Any
) -> None:
    """Emite um evento estruturado com campos de auditoria e observabilidade."""
    logger.log(level, message, extra={"extra_data": fields})


@dataclass
class PipelineTrace:
    """Agrega telemetria por etapa de uma requisicao ao pipeline RAG."""

    request_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    started_at: float = field(default_factory=time.perf_counter)
    guardrail_ms: float = 0.0
    sql_generation_ms: float = 0.0
    db_execution_ms: float = 0.0
    synthesis_ms: float = 0.0
    estimated_input_tokens: int = 0
    provider_used: str = ""
    model_used: str = ""
    fallback_triggered: bool = False
    retries_performed: int = 0

    @contextmanager
    def measure(self, stage_attr: str) -> Iterator[None]:
        """Mede a duracao em milissegundos de uma etapa especifica."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            current = getattr(self, stage_attr, 0.0)
            setattr(self, stage_attr, round(current + elapsed_ms, 2))

    @property
    def total_ms(self) -> float:
        """Retorna a latencia total da requisicao em milissegundos."""
        return round((time.perf_counter() - self.started_at) * 1000.0, 2)

    def to_dict(self) -> dict[str, Any]:
        """Serializa o trace para resposta JSON e log estruturado."""
        return {
            "request_id": self.request_id,
            "guardrail_ms": self.guardrail_ms,
            "sql_generation_ms": self.sql_generation_ms,
            "db_execution_ms": self.db_execution_ms,
            "synthesis_ms": self.synthesis_ms,
            "total_ms": self.total_ms,
            "estimated_input_tokens": self.estimated_input_tokens,
            "provider_used": self.provider_used,
            "model_used": self.model_used,
            "fallback_triggered": self.fallback_triggered,
            "retries_performed": self.retries_performed,
        }
