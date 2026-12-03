"""Grounded summarization service orchestrating retrieval and LLM generation."""

from __future__ import annotations

import time
from typing import Callable, Optional

from src.config import Settings
from src.llm.base import LLMProvider
from src.llm.factory import create_llm_provider
from src.models.schemas import (
    CitationItem,
    RetrievalStrategy,
    SearchResultItem,
    SummarizeRequest,
    SummarizeResponse,
    SummaryLength,
)
from src.retrieval.service import RetrievalService
from src.summarization.prompts import SYSTEM_PROMPT, build_user_prompt

NO_EVIDENCE_MESSAGE = (
    "No sufficiently relevant information was found in the indexed documents for your query. "
    "Try broadening your query, lowering the relevance threshold, switching to Hybrid Search, "
    "or uploading documents covering this topic."
)


class SummarizationService:
    """Retrieves top-K evidence and produces length-controlled grounded summaries with citations."""

    def __init__(
        self,
        settings: Settings,
        retrieval_service: RetrievalService,
        provider_factory: Optional[
            Callable[[Settings, str | None, str | None], LLMProvider]
        ] = None,
    ) -> None:
        self.settings = settings
        self.retrieval_service = retrieval_service
        self.provider_factory = provider_factory or create_llm_provider

    def summarize(self, request: SummarizeRequest) -> SummarizeResponse:
        total_t0 = time.perf_counter()

        search_response = self.retrieval_service.search(
            query=request.query,
            strategy=request.strategy,
            top_k=request.top_k,
            min_score=request.min_score,
            use_reranker=request.use_reranker,
        )
        results = search_response.results
        citations = self._build_citations(results)

        provider = self.provider_factory(
            self.settings,
            request.provider.value if request.provider else None,
            request.model,
        )

        if not results:
            total_ms = (time.perf_counter() - total_t0) * 1000
            return SummarizeResponse(
                query=request.query,
                summary_length=request.summary_length,
                provider_used=provider.provider_name,
                model_used=provider.model_name,
                strategy=request.strategy,
                summary=NO_EVIDENCE_MESSAGE,
                grounded=True,
                evidence_found=False,
                citations=[],
                retrieval_elapsed_ms=search_response.elapsed_ms,
                generation_elapsed_ms=0.0,
                total_elapsed_ms=round(total_ms, 2),
            )

        user_prompt, max_tokens = build_user_prompt(
            query=request.query,
            results=results,
            summary_length=request.summary_length,
        )

        gen_t0 = time.perf_counter()
        summary_text = provider.generate(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=self.settings.llm_temperature,
            max_tokens=max_tokens,
        )
        gen_ms = (time.perf_counter() - gen_t0) * 1000
        total_ms = (time.perf_counter() - total_t0) * 1000

        return SummarizeResponse(
            query=request.query,
            summary_length=request.summary_length,
            provider_used=provider.provider_name,
            model_used=provider.model_name,
            strategy=request.strategy,
            summary=summary_text,
            grounded=True,
            evidence_found=True,
            citations=citations,
            retrieval_elapsed_ms=search_response.elapsed_ms,
            generation_elapsed_ms=round(gen_ms, 2),
            total_elapsed_ms=round(total_ms, 2),
        )

    @staticmethod
    def _build_citations(results: list[SearchResultItem]) -> list[CitationItem]:
        return [
            CitationItem(
                citation_index=idx,
                document_id=item.document_id,
                document_name=item.document_name,
                source_file=item.source_file,
                page_number=item.page_number,
                chunk_id=item.chunk_id,
                excerpt=item.excerpt,
                score=item.score,
            )
            for idx, item in enumerate(results, start=1)
        ]
