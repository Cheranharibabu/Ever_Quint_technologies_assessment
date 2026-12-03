"""Factory for instantiating configured LLM providers."""

from __future__ import annotations

from src.config import Settings
from src.llm.base import LLMProvider, LLMProviderError
from src.llm.gemini_provider import GeminiProvider
from src.llm.ollama_provider import OllamaProvider
from src.llm.openai_provider import OpenAIProvider


def create_llm_provider(
    settings: Settings,
    provider_name: str | None = None,
    model_name: str | None = None,
) -> LLMProvider:
    """Create a Gemini, OpenAI, or Ollama LLMProvider from settings and optional overrides."""
    selected = (provider_name or settings.llm_provider).lower().strip()

    if selected == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model_name=model_name or settings.gemini_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if selected == "openai":
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model_name=model_name or settings.openai_model,
            base_url=settings.openai_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    if selected == "ollama":
        return OllamaProvider(
            base_url=settings.ollama_base_url,
            model_name=model_name or settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise LLMProviderError(
        f"Unsupported LLM provider '{selected}'. Expected 'gemini', 'ollama', or 'openai'."
    )
