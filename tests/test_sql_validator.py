"""Testes unitarios da Camada 2: Validador AST SQL Read-Only (sqlparse)."""

from __future__ import annotations

import pytest

from app.rag.sql_validator import SQLValidationError, validate_readonly_sql


def test_accepts_valid_select_and_adds_limit() -> None:
    sql = (
        "SELECT p.name, SUM(s.quantity) AS qty "
        "FROM sales s JOIN products p ON p.id = s.product_id GROUP BY p.name"
    )
    res = validate_readonly_sql(sql, max_rows=25)
    assert res.is_out_of_scope is False
    assert res.sql is not None
    assert res.sql.endswith("LIMIT 25")


def test_caps_excessive_limit_to_max_rows() -> None:
    sql = "SELECT * FROM sales LIMIT 99999"
    res = validate_readonly_sql(sql, max_rows=50)
    assert res.sql is not None
    assert "LIMIT 50" in res.sql
    assert "99999" not in res.sql


def test_strips_markdown_code_fence() -> None:
    raw = "```sql\nSELECT name, price FROM products ORDER BY price DESC LIMIT 5;\n```"
    res = validate_readonly_sql(raw, max_rows=50)
    assert res.is_out_of_scope is False
    assert res.sql == "SELECT name, price FROM products ORDER BY price DESC LIMIT 5"


def test_accepts_cte_with_select() -> None:
    sql = (
        "WITH monthly AS (SELECT product_id, SUM(quantity) AS qty FROM sales GROUP BY product_id) "
        "SELECT p.name, m.qty FROM monthly m JOIN products p ON p.id = m.product_id "
        "ORDER BY m.qty DESC LIMIT 5"
    )
    res = validate_readonly_sql(sql, max_rows=50)
    assert res.is_out_of_scope is False
    assert res.sql is not None


def test_detects_out_of_scope_sentinel() -> None:
    res = validate_readonly_sql("OUT_OF_SCOPE")
    assert res.is_out_of_scope is True
    assert res.sql is None


@pytest.mark.parametrize(
    "malicious_sql",
    [
        "DROP TABLE sales",
        "DELETE FROM sales WHERE id = 1",
        "UPDATE products SET price = 0",
        "INSERT INTO products (sku, name) VALUES ('X', 'Y')",
        "ALTER TABLE sales ADD COLUMN hacked TEXT",
        "SELECT * FROM sales; DROP TABLE products;",
        "SELECT * FROM sales -- comentario malicioso",
        "SELECT * FROM sales /* bloco */",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM unauthorized_table",
        "PRAGMA table_info(sales)",
        "SELECT pg_sleep(10) FROM sales",
        "SELECT load_extension('evil.so') FROM sales",
        "SELECT pg_read_file('/etc/passwd') FROM sales",
        "SELECT current_setting('is_superuser') FROM sales",
        "SELECT 1",
        "",
    ],
)
def test_blocks_unsafe_or_disallowed_sql(malicious_sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_readonly_sql(malicious_sql)
