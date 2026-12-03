"""Base interface and exceptions for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider is misconfigured, unreachable, or fails generation."""


class LLMProvider(ABC):
    """Abstract base class for pluggable LLM backends."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        """Generate a completion given system and user prompts."""

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the provider is configured/reachable."""
