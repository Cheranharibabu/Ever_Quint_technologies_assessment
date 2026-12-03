"""Google Gemini API LLM provider configured via GEMINI_API_KEY."""

from __future__ import annotations

import logging

import httpx

from src.llm.base import LLMProvider, LLMProviderError

logger = logging.getLogger("rag.llm.gemini")

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(LLMProvider):
    """Calls Google Gemini generateContent API using GEMINI_API_KEY from environment."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str = "gemini-2.5-flash",
        timeout_seconds: int = 120,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model_name = model_name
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
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env file "
                "or switch LLM_PROVIDER to 'ollama' or 'openai'."
            )

        url = f"{GEMINI_API_BASE}/models/{self.model_name}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

        try:
            resp = httpx.post(
                url,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )
            if resp.status_code >= 400:
                detail = resp.text
                try:
                    detail = resp.json().get("error", {}).get("message", resp.text)
                except Exception:
                    pass
                raise LLMProviderError(
                    f"Gemini API error ({resp.status_code}) for model '{self.model_name}': {detail}"
                )

            data = resp.json()
            candidates = data.get("candidates") or []
            if not candidates:
                raise LLMProviderError(
                    "Gemini API returned no candidates. Check safety filters or prompt size."
                )
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(part.get("text", "") for part in parts).strip()
            if not text:
                raise LLMProviderError("Gemini API returned an empty response.")
            return text
        except LLMProviderError:
            raise
        except Exception as exc:
            logger.exception("Gemini generation failed")
            raise LLMProviderError(f"Gemini generation error: {exc}") from exc
