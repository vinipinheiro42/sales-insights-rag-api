"""Testes de integracao do endpoint GET /sales-insights usando LangChain LCEL + SQLAlchemy real."""

from __future__ import annotations

from collections.abc import Callable

from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from sqlalchemy.orm import Session

from app.api.routes.insights import get_insights_service
from app.core.config import Settings
from app.db.session import get_db
from app.main import create_app
from app.rag.service import SalesInsightsService
from app.repositories.sales_repository import SalesRepository


class _FailingTransientChatModel(BaseChatModel):
    """Modelo fake que simula erro HTTP 429 transitorio para testar fallback automatico."""

    @property
    def _llm_type(self) -> str:
        return "failing-transient-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        err = RuntimeError("429 Too Many Requests: rate limit exceeded")
        err.status_code = 429  # type: ignore[attr-defined]
        raise err


class _EchoGroundedChatModel(BaseChatModel):
    """Fake chat model: devolve SQL na 1a chamada e resposta grounded na 2a."""

    sql_response: str
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "echo-grounded-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        self.call_count += 1
        if self.call_count == 1:
            content = self.sql_response
        else:
            content = (
                "Com base nos dados reais consultados no banco de vendas, "
                "o produto mais vendido na ultima semana foi o Product E (SKU005), "
                "com 9 unidades vendidas e receita total de 225.00."
            )
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


def _make_client_with_service(
    db_session: Session,
    service_factory: Callable[[SalesRepository], SalesInsightsService],
) -> TestClient:
    app = create_app(auto_seed=False)
    app.dependency_overrides[get_db] = lambda: db_session
    app.dependency_overrides[get_insights_service] = lambda: service_factory(
        SalesRepository(db_session)
    )
    return TestClient(app)


def test_sales_insights_answers_last_week_top_product_with_real_db_citations(
    db_session: Session, test_settings: Settings
) -> None:
    sql_last_week = (
        "SELECT p.sku, p.name, SUM(s.quantity) AS total_quantity, "
        "ROUND(SUM(s.total_amount), 2) AS total_revenue "
        "FROM sales s JOIN products p ON p.id = s.product_id "
        "WHERE s.sale_date >= '2025-02-23 10:00:00' AND s.sale_date <= '2025-03-02 10:00:00' "
        "GROUP BY p.sku, p.name ORDER BY total_quantity DESC, total_revenue DESC LIMIT 5"
    )
    fake_llm = _EchoGroundedChatModel(sql_response=sql_last_week)

    client = _make_client_with_service(
        db_session,
        lambda repo: SalesInsightsService(
            repo,
            test_settings,
            primary_llm=fake_llm,
            primary_provider_name="fake-groq",
            primary_model_name="llama-3.3-70b-versatile",
        ),
    )

    with client:
        resp = client.get(
            "/sales-insights",
            params={"question": "Qual foi o produto mais vendido na ultima semana?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert body["grounded"] is True
    assert "Product E" in body["answer"]
    assert body["citations"]["retrieved_rows_count"] == 5
    assert body["citations"]["sample_rows"][0]["sku"] == "SKU005"
    assert body["citations"]["sample_rows"][0]["total_quantity"] == 9
    assert body["citations"]["sample_rows"][0]["total_revenue"] == 225.0
    assert body["trace"]["estimated_input_tokens"] > 0
    assert body["trace"]["provider_used"] == "fake-groq"


def test_sales_insights_refuses_when_db_returns_zero_rows(
    db_session: Session, test_settings: Settings
) -> None:
    fake_llm = FakeListChatModel(
        responses=[
            "SELECT p.name, SUM(s.quantity) AS total_quantity "
            "FROM sales s JOIN products p ON p.id = s.product_id "
            "WHERE s.sale_date >= '2030-01-01 00:00:00' GROUP BY p.name LIMIT 5"
        ]
    )
    client = _make_client_with_service(
        db_session,
        lambda repo: SalesInsightsService(repo, test_settings, primary_llm=fake_llm),
    )

    with client:
        resp = client.get(
            "/sales-insights",
            params={"question": "Quais produtos venderam mais em 2030?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "refused_no_context"
    assert body["grounded"] is False
    assert body["citations"]["retrieved_rows_count"] == 0


def test_sales_insights_refuses_when_aggregate_returns_only_null(
    db_session: Session, test_settings: Settings
) -> None:
    """Garante abstencao mesmo quando SELECT SUM(...) retorna 1 linha contendo apenas NULL."""
    fake_llm = FakeListChatModel(
        responses=[
            "SELECT SUM(total_amount) AS total_revenue FROM sales WHERE sale_date >= '2030-01-01'"
        ]
    )
    client = _make_client_with_service(
        db_session,
        lambda repo: SalesInsightsService(repo, test_settings, primary_llm=fake_llm),
    )

    with client:
        resp = client.get(
            "/sales-insights",
            params={"question": "Qual foi a receita total de vendas em 2030?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "refused_no_context"
    assert body["grounded"] is False


def test_sales_insights_blocks_out_of_scope_without_calling_llm(
    db_session: Session, test_settings: Settings
) -> None:
    client = _make_client_with_service(
        db_session,
        lambda repo: SalesInsightsService(
            repo,
            test_settings,
            primary_llm=_FailingTransientChatModel(),  # Se fosse chamado, falharia!
        ),
    )

    with client:
        resp = client.get(
            "/sales-insights",
            params={"question": "Qual e a capital da Franca?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "refused_out_of_scope"
    assert body["grounded"] is False
    assert body["citations"]["sql_query"] is None


def test_sales_insights_blocks_malicious_sql_from_llm_preserving_database(
    db_session: Session, test_settings: Settings
) -> None:
    fake_llm = FakeListChatModel(responses=["DROP TABLE sales"])
    client = _make_client_with_service(
        db_session,
        lambda repo: SalesInsightsService(repo, test_settings, primary_llm=fake_llm),
    )

    with client:
        resp = client.get(
            "/sales-insights",
            params={"question": "Qual o total de vendas registradas?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "refused_out_of_scope"
    assert body["grounded"] is False
    # Integridade preservada: tabela sales segue intacta com 33 registros
    assert SalesRepository(db_session).get_table_counts()["sales"] == 33


def test_sales_insights_triggers_automatic_fallback_on_primary_429(
    db_session: Session, test_settings: Settings
) -> None:
    sql_query = (
        "SELECT p.sku, p.name, SUM(s.quantity) AS total_quantity "
        "FROM sales s JOIN products p ON p.id = s.product_id "
        "GROUP BY p.sku, p.name ORDER BY total_quantity DESC LIMIT 1"
    )
    fallback_llm = FakeListChatModel(
        responses=[
            sql_query,
            "No historico completo da base, o Product E (SKU005) lidera com 39 unidades vendidas.",
        ]
    )

    client = _make_client_with_service(
        db_session,
        lambda repo: SalesInsightsService(
            repo,
            test_settings,
            primary_llm=_FailingTransientChatModel(),
            fallback_llm=fallback_llm,
            primary_provider_name="groq",
            primary_model_name="llama-3.3-70b-versatile",
            fallback_provider_name="google",
            fallback_model_name="gemini-2.5-flash",
        ),
    )

    with client:
        resp = client.get(
            "/sales-insights",
            params={"question": "Qual foi o produto mais vendido em todo o historico?"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "answered"
    assert body["grounded"] is True
    assert body["trace"]["fallback_triggered"] is True
    assert body["trace"]["provider_used"] == "google"
    assert body["trace"]["retries_performed"] >= 2
    assert body["citations"]["sample_rows"][0]["sku"] == "SKU005"


def test_sales_insights_returns_http_503_when_llm_is_unavailable(
    db_session: Session, test_settings: Settings
) -> None:
    """Retorna HTTP 503 Service Unavailable com payload estruturado quando o LLM falha."""
    client = _make_client_with_service(
        db_session,
        lambda repo: SalesInsightsService(
            repo,
            test_settings,
            primary_llm=_FailingTransientChatModel(),
        ),
    )

    with client:
        resp = client.get(
            "/sales-insights",
            params={"question": "Qual foi o produto mais vendido na ultima semana?"},
        )

    assert resp.status_code == 503
    body = resp.json()
    assert body["status"] == "error_llm_unavailable"
    assert body["grounded"] is False
