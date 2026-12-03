"""Unit tests for LLMService, JSON extraction, Gemini/OpenAI error handling, and Mock provider."""

import httpx
import pytest

from app.config import Settings
from app.services.llm_service import (
    GeminiProvider,
    LLMAuthError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    OpenAIProvider,
    extract_json_object,
)


def test_extract_json_object_variants() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('Here is the JSON:\n```json\n{"b": 2}\n```') == {"b": 2}
    with pytest.raises(LLMResponseError):
        extract_json_object("not json at all")
    with pytest.raises(LLMResponseError):
        extract_json_object("   ")


def test_gemini_provider_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(llm_provider="gemini", gemini_api_key="AIzaDummyTestKey1234567890")
    provider = GeminiProvider(settings)

    class _FakeResponse:
        def __init__(self, status_code: int, data: dict) -> None:
            self.status_code = status_code
            self._data = data

        def json(self) -> dict:
            return self._data

    def _mock_post_auth(*args, **kwargs):
        return _FakeResponse(401, {})

    monkeypatch.setattr(httpx.Client, "post", _mock_post_auth)
    with pytest.raises(LLMAuthError):
        provider.generate("sys", "usr")

    def _mock_post_rate(*args, **kwargs):
        return _FakeResponse(429, {})

    monkeypatch.setattr(httpx.Client, "post", _mock_post_rate)
    with pytest.raises(LLMRateLimitError):
        provider.generate("sys", "usr")

    def _mock_post_timeout(*args, **kwargs):
        raise httpx.ReadTimeout("timed out")

    monkeypatch.setattr(httpx.Client, "post", _mock_post_timeout)
    with pytest.raises(LLMTimeoutError):
        provider.generate("sys", "usr")


def test_openai_provider_success_and_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(llm_provider="openai", openai_api_key="sk-dummy-test-key-12345678")
    provider = OpenAIProvider(settings)

    class _FakeResponse:
        def __init__(self, status_code: int, data: dict) -> None:
            self.status_code = status_code
            self._data = data

        def json(self) -> dict:
            return self._data

    monkeypatch.setattr(
        httpx.Client,
        "post",
        lambda *a, **kw: _FakeResponse(
            200, {"choices": [{"message": {"content": '{"ok": true}'}}]}
        ),
    )
    assert provider.generate("sys", "usr") == '{"ok": true}'

    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: _FakeResponse(403, {}))
    with pytest.raises(LLMAuthError):
        provider.generate("sys", "usr")
