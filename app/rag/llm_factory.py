"""Fabrica Multi-Provider de modelos LangChain (Groq Llama, Google Gemini, OpenAI, Ollama)."""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel

from app.core.config import Settings


class LLMConfigurationError(RuntimeError):
    """Levantado quando falta credencial ou configuracao valida para o provedor escolhido."""


def build_chat_model(
    settings: Settings,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> tuple[BaseChatModel, str, str]:
    """Instancia um BaseChatModel do LangChain com temperatura e hard cap de max_tokens."""
    active_provider = (provider or settings.llm_provider).strip().lower()
    active_model = (model or settings.llm_model).strip()

    if active_provider == "groq":
        if not settings.groq_api_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY nao configurada no arquivo .env. "
                "Gere uma chave gratuita em https://console.groq.com/keys "
                "ou altere LLM_PROVIDER para 'google', 'openai' ou 'ollama'."
            )
        from langchain_groq import ChatGroq

        chosen_model = active_model or "openai/gpt-oss-120b"
        llm = ChatGroq(
            model=chosen_model,
            api_key=settings.groq_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # Retries controlados explicitamente por app/rag/resilience.py
        )
        return llm, "groq", chosen_model

    if active_provider == "google":
        if not settings.google_api_key:
            raise LLMConfigurationError(
                "GOOGLE_API_KEY nao configurada no arquivo .env. "
                "Gere uma chave gratuita em https://aistudio.google.com/apikey."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        chosen_model = active_model or "gemini-2.5-flash"
        llm = ChatGoogleGenerativeAI(
            model=chosen_model,
            google_api_key=settings.google_api_key,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
        return llm, "google", chosen_model

    if active_provider == "openai":
        if not settings.openai_api_key:
            raise LLMConfigurationError("OPENAI_API_KEY nao configurada no arquivo .env.")
        from langchain_openai import ChatOpenAI

        chosen_model = active_model or "gpt-4o-mini"
        llm = ChatOpenAI(
            model=chosen_model,
            api_key=settings.openai_api_key,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,
        )
        return llm, "openai", chosen_model

    if active_provider == "ollama":
        from langchain_ollama import ChatOllama

        chosen_model = active_model or "llama3.2"
        llm = ChatOllama(
            model=chosen_model,
            base_url=settings.ollama_base_url,
            temperature=settings.llm_temperature,
            num_predict=settings.llm_max_tokens,
        )
        return llm, "ollama", chosen_model

    raise LLMConfigurationError(
        f"LLM_PROVIDER '{active_provider}' nao suportado. "
        "Use um dos valores: 'groq', 'google', 'openai' ou 'ollama'."
    )


def build_fallback_chat_model(settings: Settings) -> tuple[BaseChatModel, str, str] | None:
    """Constroi o modelo de fallback se LLM_FALLBACK_PROVIDER estiver definido."""
    if not settings.llm_fallback_provider.strip():
        return None
    return build_chat_model(
        settings,
        provider=settings.llm_fallback_provider,
        model=settings.llm_fallback_model or None,
    )
