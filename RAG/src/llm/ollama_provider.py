"""Local Ollama LLM provider requiring no API key."""

from __future__ import annotations

import logging

import httpx

from src.llm.base import LLMProvider, LLMProviderError

logger = logging.getLogger("rag.llm.ollama")


class OllamaProvider(LLMProvider):
    """Calls a local Ollama server over HTTP without any API key."""

    provider_name = "ollama"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model_name: str = "llama3.2",
        timeout_seconds: int = 120,
    ) -> None:
        # Prefer explicit IPv4 loopback over 'localhost' to avoid Windows IPv6 ::1 fallback delay
        normalized = base_url.rstrip("/").replace("://localhost", "://127.0.0.1")
        self.base_url = normalized
        self.model_name = model_name
        self.timeout_seconds = timeout_seconds

    def is_available(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            return False

    def list_local_models(self) -> list[str]:
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=3.0)
            resp.raise_for_status()
            data = resp.json()
            return [m.get("name", "") for m in data.get("models", []) if m.get("name")]
        except Exception:
            return []

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        try:
            import ollama

            client = ollama.Client(host=self.base_url, timeout=self.timeout_seconds)
            response = client.chat(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            )
            if isinstance(response, dict):
                return (response.get("message", {}).get("content") or "").strip()
            return (getattr(response.message, "content", "") or "").strip()
        except Exception as exc:
            logger.exception("Ollama generation failed")
            raise LLMProviderError(
                f"Ollama error at {self.base_url} (model '{self.model_name}'): {exc}. "
                "Ensure Ollama is running and the model is pulled (`ollama pull "
                f"{self.model_name}`)."
            ) from exc
