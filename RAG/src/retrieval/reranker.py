"""Optional lazy-loaded Cross-Encoder reranker for retrieved chunks."""

from __future__ import annotations

import logging
from typing import Protocol

from src.models.schemas import SearchResultItem

logger = logging.getLogger("rag.reranker")

_RERANKER_REGISTRY: dict[str, object] = {}


class Reranker(Protocol):
    def rerank(
        self, query: str, results: list[SearchResultItem], top_k: int
    ) -> list[SearchResultItem]: ...


class CrossEncoderReranker:
    """Re-scores retrieved query-chunk pairs using a Cross-Encoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name

    def _get_model(self):
        if self.model_name not in _RERANKER_REGISTRY:
            from sentence_transformers import CrossEncoder

            logger.info("Loading Cross-Encoder reranker: %s", self.model_name)
            _RERANKER_REGISTRY[self.model_name] = CrossEncoder(self.model_name)
        return _RERANKER_REGISTRY[self.model_name]

    def rerank(
        self, query: str, results: list[SearchResultItem], top_k: int
    ) -> list[SearchResultItem]:
        if not results:
            return []
        model = self._get_model()
        pairs = [(query, r.excerpt) for r in results]
        scores = model.predict(pairs)

        scored: list[SearchResultItem] = []
        for item, r_score in zip(results, scores):
            updated = item.model_copy(
                update={
                    "rerank_score": round(float(r_score), 6),
                    "score": round(float(r_score), 6),
                }
            )
            scored.append(updated)

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]
