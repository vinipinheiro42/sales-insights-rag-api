"""Camada 2 do RAG: validador estrito de SQL Read-Only baseado em sqlparse.

Garante que o SQL sugerido pelo LLM:
- seja exatamente 1 unico comando SELECT (ou WITH ... SELECT);
- nao contenha DDL, DML, comandos administrativos, comentarios ou multi-statements;
- acesse exclusivamente a allowlist de tabelas {products, customers, sales};
- respeite um teto maximo de linhas (LIMIT) para proteger memoria e token budget.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlparse
from sqlparse.tokens import Comment

ALLOWED_TABLES: frozenset[str] = frozenset({"products", "customers", "sales"})

FORBIDDEN_KEYWORDS: frozenset[str] = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "REPLACE",
        "GRANT",
        "REVOKE",
        "EXEC",
        "EXECUTE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "COPY",
        "CALL",
        "MERGE",
        "INTO",
        "LOAD",
        "HANDLER",
        "LOCK",
        "UNLOCK",
        "SET",
        "SHOW",
    }
)

FORBIDDEN_SYSTEM_OBJECTS: frozenset[str] = frozenset(
    {
        "sqlite_master",
        "sqlite_schema",
        "sqlite_temp_master",
        "pg_catalog",
        "pg_tables",
        "pg_shadow",
        "pg_user",
        "pg_roles",
        "information_schema",
    }
)

FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "pg_sleep",
        "load_extension",
        "pg_read_file",
        "pg_read_binary_file",
        "pg_ls_dir",
        "lo_import",
        "lo_export",
        "dblink",
        "dblink_exec",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "current_setting",
        "set_config",
    }
)

OUT_OF_SCOPE_SENTINEL = "OUT_OF_SCOPE"


class SQLValidationError(ValueError):
    """Erro levantado quando o SQL gerado viola as politicas de seguranca read-only."""


@dataclass(frozen=True)
class ValidatedSQL:
    """Resultado da validacao do SQL gerado pelo LLM."""

    is_out_of_scope: bool
    sql: str | None


def clean_llm_sql_output(raw_output: str) -> str:
    """Remove cercas markdown (```sql ... ```) e prefixos comuns de resposta de LLM."""
    text = raw_output.strip()

    fenced = re.search(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()

    text = re.sub(r"^(?:sql\s*query|sql)\s*:\s*", "", text, flags=re.IGNORECASE).strip()
    return text


def _extract_table_names(sql: str) -> set[str]:
    """Extrai nomes de tabelas referenciadas apos FROM e JOIN."""
    matches = re.findall(
        r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_.\"]*)",
        sql,
        flags=re.IGNORECASE,
    )
    cleaned: set[str] = set()
    for raw_name in matches:
        name = raw_name.strip('"').lower()
        if "." in name:
            schema_part, table_part = name.split(".", 1)
            if schema_part in FORBIDDEN_SYSTEM_OBJECTS:
                cleaned.add(schema_part)
            cleaned.add(table_part)
        else:
            cleaned.add(name)
    return cleaned


def _enforce_row_limit(sql: str, max_rows: int) -> str:
    """Garante clausula LIMIT <= max_rows para conter custo de tokens e memoria."""
    limit_match = re.search(r"\bLIMIT\s+(\d+)\b", sql, flags=re.IGNORECASE)
    if limit_match:
        current_limit = int(limit_match.group(1))
        if current_limit > max_rows:
            return re.sub(
                r"\bLIMIT\s+\d+\b",
                f"LIMIT {max_rows}",
                sql,
                count=1,
                flags=re.IGNORECASE,
            )
        return sql
    return f"{sql} LIMIT {max_rows}"


def validate_readonly_sql(raw_output: str, *, max_rows: int = 50) -> ValidatedSQL:
    """Valida e normaliza a query SQL retornada pelo LLM."""
    cleaned = clean_llm_sql_output(raw_output)
    if not cleaned:
        raise SQLValidationError("O modelo retornou uma consulta SQL vazia.")

    if cleaned.upper().strip(" .;\"'") == OUT_OF_SCOPE_SENTINEL:
        return ValidatedSQL(is_out_of_scope=True, sql=None)

    # Remove ponto e virgula terminal unico se houver, mas rejeita multiplos statements
    without_trailing_semi = cleaned.rstrip(";").strip()
    if ";" in without_trailing_semi:
        raise SQLValidationError("Multiplos statements SQL separados por ';' nao sao permitidos.")

    if any(marker in without_trailing_semi for marker in ("--", "/*", "*/")):
        raise SQLValidationError("Comentarios SQL nao sao permitidos por seguranca.")

    parsed = [stmt for stmt in sqlparse.parse(without_trailing_semi) if str(stmt).strip()]
    if len(parsed) != 1:
        raise SQLValidationError("A consulta deve conter exatamente um unico comando SELECT.")

    statement = parsed[0]
    first_token = without_trailing_semi.split(None, 1)[0].upper()
    if first_token not in {"SELECT", "WITH"} or statement.get_type() != "SELECT":
        raise SQLValidationError("Somente consultas SELECT de leitura sao permitidas.")

    # Varre todos os tokens planos contra comentarios e palavras-chave proibidas
    for token in statement.flatten():
        if token.ttype in Comment:
            raise SQLValidationError("Comentarios SQL nao sao permitidos.")
        upper_val = token.value.upper().strip()
        if upper_val in FORBIDDEN_KEYWORDS:
            raise SQLValidationError(f"Comando SQL proibido detectado: '{upper_val}'.")
        lower_val = token.value.lower().strip('"')
        if lower_val in FORBIDDEN_SYSTEM_OBJECTS:
            raise SQLValidationError(f"Acesso a tabela de sistema proibido: '{lower_val}'.")
        if lower_val in FORBIDDEN_FUNCTIONS:
            raise SQLValidationError(f"Funcao SQL proibida por seguranca: '{lower_val}'.")

    # Valida allowlist de tabelas (permite CTEs declaradas com WITH <nome> AS)
    cte_pattern = r"\b(?:WITH|,)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+AS\s*\("
    cte_names = {
        m.lower()
        for m in re.findall(cte_pattern, without_trailing_semi, flags=re.IGNORECASE)
    }
    referenced_tables = _extract_table_names(without_trailing_semi)
    if not referenced_tables:
        raise SQLValidationError("A consulta deve consultar explicitamente as tabelas de vendas.")

    unknown_tables = referenced_tables - ALLOWED_TABLES - cte_names
    if unknown_tables:
        raise SQLValidationError(
            f"Tabela(s) nao autorizada(s) na consulta: {', '.join(sorted(unknown_tables))}."
        )

    safe_sql = _enforce_row_limit(without_trailing_semi, max_rows=max_rows)
    return ValidatedSQL(is_out_of_scope=False, sql=safe_sql)
