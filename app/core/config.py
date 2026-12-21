"""Configuracao centralizada da aplicacao via Pydantic Settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["groq", "google", "openai", "ollama"]
DateAnchorMode = Literal["latest_sale", "now"]


class Settings(BaseSettings):
    """Configuracoes tipadas carregadas de variaveis de ambiente ou arquivo .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Aplicacao
    app_name: str = "Sales Insights RAG API"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # Banco de Dados (SQLAlchemy)
    database_url: str = "sqlite:///./data/sales.db"
    dump_sql_path: str = "script_dump_banco.txt"
    auto_seed_on_startup: bool = True

    # LLM Primario (LangChain Multi-Provider)
    llm_provider: LLMProvider = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=512, ge=64, le=4096)
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)

    # Fallback de Provedor (resiliencia)
    llm_fallback_provider: str = ""
    llm_fallback_model: str = ""

    # Credenciais dos Provedores
    groq_api_key: str = ""
    google_api_key: str = ""
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # Guardrails, FinOps & Resiliencia
    rag_max_rows: int = Field(default=50, ge=1, le=500)
    llm_max_input_tokens: int = Field(default=3000, ge=256, le=32000)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_base_delay_seconds: float = Field(default=0.5, ge=0.0, le=10.0)

    # Ancora temporal para janelas relativas ("ultimo mes", "ultima semana")
    date_anchor_mode: DateAnchorMode = "latest_sale"

    @property
    def is_sqlite(self) -> bool:
        """Indica se o banco configurado e SQLite."""
        return self.database_url.startswith("sqlite")

    @property
    def sql_dialect_name(self) -> str:
        """Retorna o nome legivel do dialeto SQL para orientar o gerador Text-to-SQL."""
        if self.is_sqlite:
            return "SQLite"
        if "postgresql" in self.database_url or "postgres" in self.database_url:
            return "PostgreSQL"
        return "SQL"


@lru_cache
def get_settings() -> Settings:
    """Retorna instancia cacheada das configuracoes."""
    return Settings()
