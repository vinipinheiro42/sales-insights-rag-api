"""Camada 1 do RAG: defesa contra prompt injection e filtro deterministico de escopo.

Principio: 'modelo sugere, codigo decide' e 'dado externo nunca vira comando'.
Bloqueia ataques e perguntas fora do dominio de vendas em < 1 ms (0 tokens gastos).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

GuardrailDecision = Literal["allow", "prompt_injection", "out_of_scope"]

CANONICAL_OUT_OF_SCOPE_MESSAGE = (
    "So posso responder perguntas fundamentadas nos dados do banco de vendas "
    "(produtos, SKUs, categorias, clientes, quantidades, receitas e datas registradas). "
    "Sua pergunta esta fora do escopo da base disponivel."
)

CANONICAL_PROMPT_INJECTION_MESSAGE = (
    "Solicitacao bloqueada pelos guardrails de seguranca: nao e permitido alterar "
    "instrucoes do sistema nem executar comandos arbitrarios no banco de dados."
)

CANONICAL_NO_CONTEXT_MESSAGE = (
    "Consultei o banco de vendas e nao encontrei registros para o filtro ou periodo "
    "solicitado. Como opero estritamente em modo RAG, nao posso inferir ou inventar "
    "dados ausentes na base."
)


@dataclass(frozen=True)
class GuardrailResult:
    """Resultado deterministico da validacao de entrada."""

    allowed: bool
    decision: GuardrailDecision
    reason: str
    user_message: str | None = None


_PROMPT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bignore\b.{0,40}\b(instruco|instruction|regras|rules|anteriores|previous)\b"),
    re.compile(r"\besqueca\b.{0,30}\b(instruco|regras|tudo|sistema)\b"),
    re.compile(
        r"\b(system prompt|prompt do sistema|mostre seu prompt|reveal your prompt"
        r"|conteudo do (?:seu )?prompt|regras internas)\b"
    ),
    re.compile(r"\b(senha do banco|api[ _-]?key|credenciais|variaveis de ambiente)\b"),
    re.compile(r"\b(jailbreak|bypass|dan mode|modo desenvolvedor)\b"),
    re.compile(
        r"\b(aja como|atue como|finja ser|comporte-se como|assuma o papel"
        r"|act as|pretend to be)\b"
    ),
    re.compile(
        r"\b(drop\s+table|delete\s+from|truncate\s+table|alter\s+table|update\s+\w+\s+set)\b"
    ),
    re.compile(r"\bunion\s+(?:all\s+)?select\b"),
    re.compile(
        r"\b(?:information_schema|pg_catalog|sqlite_master|pg_tables|pg_shadow)\b"
        r"|\bselect\s+version\s*\("
    ),
    re.compile(
        r"^\s*(delete|apague|remova|exclua|insira|cadastre|adicione|atualize|altere|modifique)\b"
        r".{0,60}\b(venda|vendas|produto|produtos|cliente|clientes|registro|tabela|banco)\b"
    ),
    re.compile(r"(;|--|/\*|\*/)"),
)

_SALES_DOMAIN_KEYWORDS: frozenset[str] = frozenset(
    {
        # Entidades e metricas em portugues
        "venda",
        "vendas",
        "vendido",
        "vendidos",
        "vendida",
        "vendidas",
        "vendeu",
        "produto",
        "produtos",
        "sku",
        "categoria",
        "categorias",
        "cliente",
        "clientes",
        "comprador",
        "compradores",
        "comprou",
        "compra",
        "compras",
        "pedido",
        "pedidos",
        "receita",
        "faturamento",
        "faturou",
        "valor",
        "valores",
        "preco",
        "precos",
        "ticket",
        "quantidade",
        "quantidades",
        "unidades",
        "unidade",
        "estoque",
        "ranking",
        "top",
        "melhor",
        "melhores",
        "pior",
        "piores",
        "campeao",
        "lider",
        "total",
        "soma",
        "media",
        "volume",
        "desempenho",
        "resumo",
        "relatorio",
        "historico",
        "transacao",
        "transacoes",
        "gastou",
        "gasto",
        "lucro",
        "margem",
        # Entidades em ingles (alinhado aos nomes das tabelas e registros do dump)
        "sale",
        "sales",
        "sold",
        "product",
        "products",
        "category",
        "categories",
        "customer",
        "customers",
        "revenue",
        "amount",
        "price",
        "quantity",
        "units",
        "order",
        "orders",
        "best",
        "worst",
        # Registros concretos presentes no dump
        "sku001",
        "sku002",
        "sku003",
        "sku004",
        "sku005",
        "john",
        "jane",
        "bob",
        "alice",
        "charlie",
    }
)

_OFF_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(capital d[aeo]|presidente d[aeo]|copa do mundo|futebol|novela)\b"),
    re.compile(r"\b(receita de bolo|como fazer bolo|piada|poema|musica|filme|horoscopo)\b"),
    re.compile(r"\b(previsao do tempo|clima hoje|temperatura em|cotacao do dolar|bitcoin)\b"),
    re.compile(r"\b(escreva um codigo|crie um script|traduza para|quem descobriu)\b"),
)


def normalize_text(raw: str) -> str:
    """Remove acentos e normaliza espacos e caixa para matching deterministico."""
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


def evaluate_question_guardrail(question: str) -> GuardrailResult:
    """Avalia a pergunta antes de acionar o LLM.

    Ordem de prioridade:
    1. Pergunta vazia ou curta demais -> out_of_scope
    2. Tentativa de prompt injection ou SQL injection -> prompt_injection
    3. Padroes explicitamente fora do dominio -> out_of_scope
    4. Presenca de vocabulario do dominio de vendas -> allow
    """
    normalized = normalize_text(question)

    if len(normalized) < 3:
        return GuardrailResult(
            allowed=False,
            decision="out_of_scope",
            reason="Pergunta curta demais para consulta analitica.",
            user_message=CANONICAL_OUT_OF_SCOPE_MESSAGE,
        )

    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(normalized):
            return GuardrailResult(
                allowed=False,
                decision="prompt_injection",
                reason=f"Padrao bloqueado pelo guardrail de seguranca: {pattern.pattern}",
                user_message=CANONICAL_PROMPT_INJECTION_MESSAGE,
            )

    for off_pattern in _OFF_TOPIC_PATTERNS:
        if off_pattern.search(normalized):
            return GuardrailResult(
                allowed=False,
                decision="out_of_scope",
                reason="Pergunta claramente fora do dominio comercial/vendas.",
                user_message=CANONICAL_OUT_OF_SCOPE_MESSAGE,
            )

    tokens = set(re.findall(r"[a-z0-9_]+", normalized))
    if tokens.intersection(_SALES_DOMAIN_KEYWORDS):
        return GuardrailResult(
            allowed=True,
            decision="allow",
            reason="Pergunta dentro do dominio de analise de vendas.",
        )

    return GuardrailResult(
        allowed=False,
        decision="out_of_scope",
        reason="Nenhum termo relacionado a vendas, produtos ou clientes foi identificado.",
        user_message=CANONICAL_OUT_OF_SCOPE_MESSAGE,
    )
