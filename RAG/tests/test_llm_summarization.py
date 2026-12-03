"""Unit tests for LLM provider config, grounded summarization, length modes, and citations."""

from pathlib import Path

import pytest

from src.llm.base import LLMProvider, LLMProviderError
from src.llm.factory import create_llm_provider
from src.llm.gemini_provider import GeminiProvider
from src.llm.ollama_provider import OllamaProvider
from src.llm.openai_provider import OpenAIProvider
from src.models.schemas import (
    LLMProviderName,
    RetrievalStrategy,
    SummarizeRequest,
    SummaryLength,
)
from src.summarization.summarizer import NO_EVIDENCE_MESSAGE, SummarizationService


class MockLLMProvider(LLMProvider):
    provider_name = "mock"
    model_name = "mock-rag-model"

    def __init__(self) -> None:
        self.captured_prompts: list[tuple[str, str, int]] = []

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        self.captured_prompts.append((system_prompt, user_prompt, max_tokens))
        return f"Grounded summary based on retrieved context [1]. (budget={max_tokens})"


def test_provider_factory_and_missing_keys(monkeypatch, test_settings) -> None:
    ollama_p = create_llm_provider(test_settings, provider_name="ollama")
    assert isinstance(ollama_p, OllamaProvider)

    openai_p = create_llm_provider(test_settings, provider_name="openai")
    assert isinstance(openai_p, OpenAIProvider)
    assert openai_p.is_available() is False
    with pytest.raises(LLMProviderError, match="OPENAI_API_KEY"):
        openai_p.generate("sys", "user")

    gemini_p = create_llm_provider(test_settings, provider_name="gemini")
    assert isinstance(gemini_p, GeminiProvider)
    assert gemini_p.is_available() is False
    with pytest.raises(LLMProviderError, match="GEMINI_API_KEY"):
        gemini_p.generate("sys", "user")

    # Mocked Gemini HTTP response test
    class _FakeResp:
        status_code = 200

        @staticmethod
        def json():
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "Gemini grounded answer [1]."}]}}
                ]
            }

    monkeypatch.setattr("src.llm.gemini_provider.httpx.post", lambda *a, **kw: _FakeResp())
    gemini_ok = GeminiProvider(api_key="test-key", model_name="gemini-2.5-flash")
    assert gemini_ok.is_available() is True
    assert gemini_ok.generate("sys", "user") == "Gemini grounded answer [1]."

    with pytest.raises(LLMProviderError, match="Unsupported LLM provider"):
        create_llm_provider(test_settings, provider_name="unknown_provider")


def test_summarization_lengths_citations_and_abstention(
    test_container, test_settings, sample_files: dict[str, Path]
) -> None:
    test_container.ingestion_pipeline.ingest_files(list(sample_files.values()))
    mock_llm = MockLLMProvider()
    summarizer = SummarizationService(
        settings=test_settings,
        retrieval_service=test_container.retrieval_service,
        provider_factory=lambda cfg, pname, mname: mock_llm,
    )

    budgets = {}
    for length in (SummaryLength.SHORT, SummaryLength.MEDIUM, SummaryLength.DETAILED):
        resp = summarizer.summarize(
            SummarizeRequest(
                query="How does Hybrid RAG combine BM25 and FAISS?",
                strategy=RetrievalStrategy.HYBRID,
                top_k=3,
                summary_length=length,
                provider=LLMProviderName.OLLAMA,
            )
        )
        assert resp.evidence_found is True
        assert resp.grounded is True
        assert len(resp.citations) >= 1
        assert resp.citations[0].document_name == "rag_architecture"
        assert resp.citations[0].page_number == 2
        budgets[length] = mock_llm.captured_prompts[-1][2]

    assert budgets[SummaryLength.SHORT] < budgets[SummaryLength.MEDIUM] < budgets[SummaryLength.DETAILED]

    # Unrelated query with high min_score triggers abstention without calling LLM
    calls_before = len(mock_llm.captured_prompts)
    no_ev = summarizer.summarize(
        SummarizeRequest(
            query="completely unrelated submarine recipe",
            strategy=RetrievalStrategy.HYBRID,
            top_k=3,
            min_score=0.9,
        )
    )
    assert no_ev.evidence_found is False
    assert no_ev.summary == NO_EVIDENCE_MESSAGE
    assert no_ev.citations == []
    assert len(mock_llm.captured_prompts) == calls_before
