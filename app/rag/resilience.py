"""Resiliencia de producao para chamadas de LLM via LangChain.

Implementa as praticas essenciais de operacao:
- Pre-checagem do orcamento de tokens antes de chamar o provedor (FinOps / janela);
- Circuit Breaker leve por provedor/modelo (pula direto para o fallback em janela de cooldown);
- Retry com backoff exponencial + jitter exclusivamente para erros transitorios
  (429 rate limit, 5xx, timeout, falha de rede — nunca faz retry em erro 400/payload);
- Fallback automatico para provedor/modelo reserva quando configurado.
"""

from __future__ import annotations

import math
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


class TokenBudgetExceededError(ValueError):
    """Levantado quando o prompt ultrapassa o teto de tokens de entrada configurado."""


@dataclass(frozen=True)
class InvocationResult:
    """Resultado encapsulado com metadados de resiliencia para observabilidade."""

    output: Any
    provider_used: str
    model_used: str
    fallback_triggered: bool
    retries_performed: int
    circuit_breaker_short_circuited: bool = False


class CircuitBreaker:
    """Circuit Breaker thread-safe leve por chave (provider:model).

    Quando um provedor acumula falhas transitorias (ex.: 429 rate limit / 5xx),
    abre o circuito por `cooldown_seconds`, desviando imediatamente para o fallback
    sem desperdiçar latencia em novas tentativas fadadas a falha.
    """

    def __init__(self, *, failure_threshold: int = 2, cooldown_seconds: float = 15.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._failures: dict[str, int] = {}
        self._opened_until: dict[str, float] = {}

    def is_open(self, key: str, *, now: float | None = None) -> bool:
        """Retorna True se o circuito estiver aberto para a chave informada."""
        current = time.monotonic() if now is None else now
        with self._lock:
            until = self._opened_until.get(key, 0.0)
            if current < until:
                return True
            if until > 0.0:
                self._opened_until.pop(key, None)
                self._failures.pop(key, None)
            return False

    def record_success(self, key: str) -> None:
        """Fecha o circuito e zera falhas apos chamada bem-sucedida."""
        with self._lock:
            self._failures.pop(key, None)
            self._opened_until.pop(key, None)

    def record_failure(self, key: str, *, now: float | None = None) -> bool:
        """Incrementa contador de falhas e abre circuito ao atingir o limiar."""
        current = time.monotonic() if now is None else now
        with self._lock:
            count = self._failures.get(key, 0) + 1
            self._failures[key] = count
            if count >= self.failure_threshold:
                self._opened_until[key] = current + self.cooldown_seconds
                return True
            return False

    def reset(self) -> None:
        """Limpa estado do circuito (util em testes)."""
        with self._lock:
            self._failures.clear()
            self._opened_until.clear()


DEFAULT_CIRCUIT_BREAKER = CircuitBreaker(failure_threshold=2, cooldown_seconds=15.0)


def estimate_tokens(text: str) -> int:
    """Estima contagem de tokens de entrada sem depender de download externo de vocabularios.

    Calibrado conservadoramente (~3.8 caracteres por token em PT-BR + SQL/JSON).
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.8))


def enforce_token_budget(text: str, *, max_input_tokens: int) -> int:
    """Valida previamente se o texto cabe no orcamento de tokens antes de chamar o LLM."""
    estimated = estimate_tokens(text)
    if estimated > max_input_tokens:
        raise TokenBudgetExceededError(
            f"Prompt excedeu o orcamento de entrada ({estimated} > {max_input_tokens} tokens)."
        )
    return estimated


def is_transient_error(exc: Exception) -> bool:
    """Classifica se a excecao e transitoria (elegivel a retry) ou permanente (falha rapida).

    - Transitorios (retry=True): HTTP 429, 500, 502, 503, 504, timeout, erro de conexao.
    - Permanentes (retry=False): HTTP 400, 401, 403, 404, 422, ValueError, TypeError.
    """
    if isinstance(exc, (ValueError, TypeError, TokenBudgetExceededError)):
        return False

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)

    if isinstance(status_code, int):
        if status_code in {400, 401, 403, 404, 422}:
            return False
        if status_code in {408, 429, 500, 502, 503, 504}:
            return True

    class_name = exc.__class__.__name__.lower()
    message = str(exc).lower()
    combined = f"{class_name} {message}"

    permanent_markers = (
        "400",
        "401",
        "403",
        "404",
        "422",
        "bad request",
        "invalid_request",
        "invalid argument",
        "authentication",
        "unauthorized",
        "api key",
    )
    if any(marker in combined for marker in permanent_markers):
        return False

    transient_markers = (
        "429",
        "500",
        "502",
        "503",
        "504",
        "rate limit",
        "ratelimit",
        "too many requests",
        "resource exhausted",
        "timeout",
        "timed out",
        "connection",
        "service unavailable",
        "overloaded",
        "temporarily unavailable",
    )
    return any(marker in combined for marker in transient_markers)


def invoke_with_retry_and_fallback[T](
    primary_fn: Callable[[], T],
    *,
    primary_provider: str,
    primary_model: str,
    fallback_fn: Callable[[], T] | None = None,
    fallback_provider: str = "",
    fallback_model: str = "",
    max_retries: int = 2,
    base_delay_seconds: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
    circuit_breaker: CircuitBreaker | None = None,
) -> InvocationResult:
    """Executa chamada ao LLM com circuit breaker, backoff exponencial + jitter e fallback."""
    circuit_key = f"{primary_provider}:{primary_model}"

    # Se o circuito do primario estiver aberto e houver fallback, roteia direto sem esperar
    if (
        circuit_breaker is not None
        and fallback_fn is not None
        and circuit_breaker.is_open(circuit_key)
    ):
        output = fallback_fn()
        return InvocationResult(
            output=output,
            provider_used=fallback_provider or "fallback",
            model_used=fallback_model or "fallback",
            fallback_triggered=True,
            retries_performed=0,
            circuit_breaker_short_circuited=True,
        )

    retries_performed = 0
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            output = primary_fn()
            if circuit_breaker is not None:
                circuit_breaker.record_success(circuit_key)
            return InvocationResult(
                output=output,
                provider_used=primary_provider,
                model_used=primary_model,
                fallback_triggered=False,
                retries_performed=retries_performed,
            )
        except Exception as exc:
            last_exc = exc
            transient = is_transient_error(exc)
            if transient and circuit_breaker is not None:
                circuit_breaker.record_failure(circuit_key)

            can_retry = attempt < max_retries and transient
            if can_retry:
                retries_performed += 1
                jitter = random.uniform(0.0, base_delay_seconds * 0.5)
                delay = (base_delay_seconds * (2**attempt)) + jitter
                sleep_fn(delay)
                continue
            break

    # Se esgotou tentativas transitorias e ha fallback configurado, executa com 1 retry leve
    if fallback_fn is not None and last_exc is not None and is_transient_error(last_exc):
        try:
            output = fallback_fn()
        except Exception as fb_exc:
            if is_transient_error(fb_exc):
                sleep_fn(max(base_delay_seconds, 0.25))
                output = fallback_fn()
            else:
                raise
        return InvocationResult(
            output=output,
            provider_used=fallback_provider or "fallback",
            model_used=fallback_model or "fallback",
            fallback_triggered=True,
            retries_performed=retries_performed,
        )

    assert last_exc is not None
    raise last_exc
