"""OpenAI API LLM provider configured via environment variables."""

from __future__ import annotations

import logging

from src.llm.base import LLMProvider, LLMProviderError

logger = logging.getLogger("rag.llm.openai")


class OpenAIProvider(LLMProvider):
    """Calls OpenAI Chat Completions API using OPENAI_API_KEY from environment."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-4o-mini",
        base_url: str = "",
        timeout_seconds: int = 120,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
        self.base_url = (base_url or "").strip()
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        return bool(self.api_key)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        if not self.api_key:
            raise LLMProviderError(
                "OPENAI_API_KEY is not configured. Set OPENAI_API_KEY in your .env file "
                "or switch LLM_PROVIDER=ollama."
            )

        try:
            from openai import OpenAI

            client_kwargs: dict = {
                "api_key": self.api_key,
                "timeout": self.timeout_seconds,
            }
            if self.base_url:
                client_kwargs["base_url"] = self.base_url

            client = OpenAI(**client_kwargs)
            response = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            return (content or "").strip()
        except LLMProviderError:
            raise
        except Exception as exc:
            logger.exception("OpenAI generation failed")
            raise LLMProviderError(f"OpenAI generation error: {exc}") from exc
