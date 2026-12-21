"""Testes unitarios do modulo de resiliencia (retry backoff+jitter, fallback, token cap)."""

from __future__ import annotations

import pytest

from app.rag.resilience import (
    CircuitBreaker,
    TokenBudgetExceededError,
    enforce_token_budget,
    estimate_tokens,
    invoke_with_retry_and_fallback,
    is_transient_error,
)


class _TransientRateLimitError(RuntimeError):
    status_code = 429


class _BadRequestError(RuntimeError):
    status_code = 400


def test_classifies_transient_vs_permanent_errors() -> None:
    assert is_transient_error(_TransientRateLimitError("429 Too Many Requests")) is True
    assert is_transient_error(TimeoutError("Request timed out")) is True
    assert is_transient_error(ConnectionError("Connection reset")) is True
    assert is_transient_error(_BadRequestError("400 Bad Request")) is False
    assert is_transient_error(ValueError("invalid payload")) is False


def test_retries_transient_error_with_exponential_backoff_and_succeeds() -> None:
    calls = {"count": 0}
    delays: list[float] = []

    def flaky_primary() -> str:
        calls["count"] += 1
        if calls["count"] < 3:
            raise _TransientRateLimitError("429 rate limit")
        return "ok-after-retries"

    res = invoke_with_retry_and_fallback(
        flaky_primary,
        primary_provider="groq",
        primary_model="llama-3.3-70b-versatile",
        max_retries=2,
        base_delay_seconds=0.5,
        sleep_fn=delays.append,
    )

    assert res.output == "ok-after-retries"
    assert res.retries_performed == 2
    assert res.fallback_triggered is False
    assert len(delays) == 2
    # Backoff exponencial: tentativa 1 >= 0.5s, tentativa 2 >= 1.0s
    assert delays[0] >= 0.5
    assert delays[1] >= 1.0


def test_never_retries_permanent_400_error() -> None:
    calls = {"count": 0}

    def bad_request_primary() -> str:
        calls["count"] += 1
        raise _BadRequestError("400 Bad Request")

    with pytest.raises(_BadRequestError):
        invoke_with_retry_and_fallback(
            bad_request_primary,
            primary_provider="groq",
            primary_model="llama-3.3-70b-versatile",
            fallback_fn=lambda: "should-not-run-on-400",
            max_retries=3,
            base_delay_seconds=0.0,
        )

    assert calls["count"] == 1


def test_triggers_fallback_provider_after_transient_exhaustion() -> None:
    primary_calls = {"count": 0}

    def always_rate_limited() -> str:
        primary_calls["count"] += 1
        raise _TransientRateLimitError("429 quota exceeded")

    res = invoke_with_retry_and_fallback(
        always_rate_limited,
        primary_provider="groq",
        primary_model="llama-3.3-70b-versatile",
        fallback_fn=lambda: "fallback-answer",
        fallback_provider="google",
        fallback_model="gemini-2.5-flash",
        max_retries=1,
        base_delay_seconds=0.0,
        sleep_fn=lambda _d: None,
    )

    assert primary_calls["count"] == 2
    assert res.output == "fallback-answer"
    assert res.fallback_triggered is True
    assert res.provider_used == "google"
    assert res.model_used == "gemini-2.5-flash"
    assert res.retries_performed == 1


def test_token_budget_precheck_blocks_oversized_prompt() -> None:
    assert estimate_tokens("") == 0
    assert enforce_token_budget("Pergunta curta sobre vendas", max_input_tokens=100) > 0

    huge_text = "vendas " * 5000
    with pytest.raises(TokenBudgetExceededError):
        enforce_token_budget(huge_text, max_input_tokens=100)


def test_circuit_breaker_short_circuits_directly_to_fallback_when_open() -> None:
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0)
    primary_calls = {"count": 0}

    def failing_primary() -> str:
        primary_calls["count"] += 1
        raise _TransientRateLimitError("429 quota exceeded")

    # 1a requisicao: falha 2 vezes no primario (abre circuito) e cai no fallback
    res1 = invoke_with_retry_and_fallback(
        failing_primary,
        primary_provider="groq",
        primary_model="openai/gpt-oss-120b",
        fallback_fn=lambda: "fallback-1",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-20b",
        max_retries=1,
        base_delay_seconds=0.0,
        sleep_fn=lambda _d: None,
        circuit_breaker=cb,
    )
    assert res1.output == "fallback-1"
    assert res1.fallback_triggered is True
    assert res1.circuit_breaker_short_circuited is False
    assert primary_calls["count"] == 2

    # 2a requisicao dentro do cooldown: pula o primario direto (0 chamadas extras!)
    res2 = invoke_with_retry_and_fallback(
        failing_primary,
        primary_provider="groq",
        primary_model="openai/gpt-oss-120b",
        fallback_fn=lambda: "fallback-2",
        fallback_provider="groq",
        fallback_model="openai/gpt-oss-20b",
        max_retries=1,
        base_delay_seconds=0.0,
        sleep_fn=lambda _d: None,
        circuit_breaker=cb,
    )
    assert res2.output == "fallback-2"
    assert res2.fallback_triggered is True
    assert res2.circuit_breaker_short_circuited is True
    assert primary_calls["count"] == 2  # Circuito aberto evitou desperdicio de chamada!
