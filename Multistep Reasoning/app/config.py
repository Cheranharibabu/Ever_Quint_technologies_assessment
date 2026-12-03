"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

# Load .env from project root if present without overriding explicit env vars
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=_PROJECT_ROOT / ".env", override=False)

ProviderName = Literal["gemini", "openai", "mock"]


class ConfigurationError(ValueError):
    """Raised when required provider or runtime configuration is invalid or missing."""


class Settings(BaseModel):
    """Validated runtime settings for the reasoning agent."""

    app_name: str = "Multi-Step Reasoning Agent with Self-Checking"
    app_version: str = "1.0.0"

    llm_provider: ProviderName = Field(default="mock")
    gemini_api_key: str = Field(default="")
    gemini_model: str = Field(default="gemini-3.5-flash-lite")
    openai_api_key: str = Field(default="")
    openai_model: str = Field(default="gpt-4o-mini")

    max_retries: int = Field(default=2, ge=0, le=5)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    request_timeout: float = Field(default=30.0, gt=0.0, le=120.0)

    log_level: str = Field(default="INFO")
    log_file: str = Field(default="logs/example_runs.jsonl")

    @field_validator("llm_provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: str) -> str:
        if not value:
            return "mock"
        return str(value).strip().lower()

    @field_validator("log_level", mode="before")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        level = str(value or "INFO").strip().upper()
        return level if level in allowed else "INFO"

    def validate_active_provider(self) -> None:
        """Ensure required credentials and model names exist for the configured provider."""
        if self.llm_provider == "gemini":
            if not self.gemini_api_key.strip():
                raise ConfigurationError(
                    "LLM_PROVIDER is set to 'gemini', but GEMINI_API_KEY is missing. "
                    "Set GEMINI_API_KEY in your .env file or switch LLM_PROVIDER=mock for offline mode."
                )
            if not self.gemini_model.strip():
                raise ConfigurationError(
                    "LLM_PROVIDER is set to 'gemini', but GEMINI_MODEL is empty. "
                    "Set GEMINI_MODEL (e.g., gemini-2.5-flash) in your .env file."
                )
        elif self.llm_provider == "openai":
            if not self.openai_api_key.strip():
                raise ConfigurationError(
                    "LLM_PROVIDER is set to 'openai', but OPENAI_API_KEY is missing. "
                    "Set OPENAI_API_KEY in your .env file or switch LLM_PROVIDER=mock for offline mode."
                )
            if not self.openai_model.strip():
                raise ConfigurationError(
                    "LLM_PROVIDER is set to 'openai', but OPENAI_MODEL is empty. "
                    "Set OPENAI_MODEL (e.g., gpt-4o-mini) in your .env file."
                )

    def active_model_name(self) -> str:
        """Return the configured model name for the active provider."""
        if self.llm_provider == "gemini":
            return self.gemini_model
        if self.llm_provider == "openai":
            return self.openai_model
        return "mock-deterministic-v1"

    def masked_summary(self) -> dict[str, object]:
        """Return a safe configuration summary with secrets redacted."""
        return {
            "llm_provider": self.llm_provider,
            "model": self.active_model_name(),
            "gemini_api_key_configured": bool(self.gemini_api_key.strip()),
            "openai_api_key_configured": bool(self.openai_api_key.strip()),
            "max_retries": self.max_retries,
            "temperature": self.temperature,
            "request_timeout": self.request_timeout,
            "log_level": self.log_level,
        }


def load_settings_from_env() -> Settings:
    """Build a fresh Settings instance from the current environment variables."""
    return Settings(
        llm_provider=os.getenv("LLM_PROVIDER", "mock"),
        gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        max_retries=int(os.getenv("MAX_RETRIES", "2")),
        temperature=float(os.getenv("TEMPERATURE", "0.0")),
        request_timeout=float(os.getenv("REQUEST_TIMEOUT", "30.0")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        log_file=os.getenv("LOG_FILE", "logs/example_runs.jsonl"),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return load_settings_from_env()
