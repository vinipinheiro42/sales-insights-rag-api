"""Testes de integracao para GET /health e GET /top-products contra o dump real."""

from __future__ import annotations

from fastapi.testclient import TestClient


def test_health_endpoint_confirms_seeded_dump_counts(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()

    assert data["status"] == "ok"
    assert data["tables"] == {"products": 5, "customers": 5, "sales": 33}
    assert data["sales_date_range"]["min_sale_date"] == "2025-01-05 10:30:45"
    assert data["sales_date_range"]["max_sale_date"] == "2025-03-02 10:00:00"


def test_top_products_returns_exact_ground_truth_ranking(client: TestClient) -> None:
    """Valida o gabarito exato do dump para os 5 produtos mais vendidos nos ultimos 30 dias."""
    resp = client.get("/top-products")
    assert resp.status_code == 200
    body = resp.json()

    assert body["anchor_mode"] == "latest_sale"
    assert body["window_days"] == 30
    assert body["reference_date"] == "2025-03-02T10:00:00"
    assert body["total_returned"] == 5

    expected = [
        (1, "SKU005", "Product E", 24, 600.00),
        (2, "SKU001", "Product A", 16, 175.84),
        (3, "SKU003", "Product C", 13, 204.75),
        (4, "SKU004", "Product D", 8, 240.00),
        (5, "SKU002", "Product B", 8, 164.00),
    ]

    for item, (rank, sku, name, qty, rev) in zip(body["products"], expected, strict=True):
        assert item["rank"] == rank
        assert item["sku"] == sku
        assert item["name"] == name
        assert item["total_quantity"] == qty
        assert item["total_revenue"] == rev


def test_top_products_with_anchor_now_returns_empty_on_historical_dump(
    client: TestClient,
) -> None:
    """Demonstra explicitamente a 'pegadinha' de datas quando anchor=now e usado na base de 2025."""
    resp = client.get("/top-products", params={"anchor": "now"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["anchor_mode"] == "now"
    assert body["total_returned"] == 0
    assert body["products"] == []
