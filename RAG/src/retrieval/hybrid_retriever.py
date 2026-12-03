"""Hybrid retrieval combining BM25 and dense semantic search via Reciprocal Rank Fusion."""

from __future__ import annotations

from dataclasses import dataclass

from src.models.schemas import RetrievalStrategy, SearchResultItem
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.semantic_retriever import SemanticRetriever


@dataclass
class _FusedCandidate:
    item: SearchResultItem
    rrf_score: float = 0.0
    keyword_score: float | None = None
    semantic_score: float | None = None


class HybridRetriever:
    """Fuses BM25 and semantic rankings with Reciprocal Rank Fusion (RRF) and deduplication."""

    def __init__(
        self,
        keyword_retriever: KeywordRetriever,
        semantic_retriever: SemanticRetriever,
        rrf_k: int = 60,
    ) -> None:
        self.keyword_retriever = keyword_retriever
        self.semantic_retriever = semantic_retriever
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_keyword_score: float = 0.0,
        min_semantic_score: float = 0.25,
        min_rrf_score: float = 0.0,
    ) -> list[SearchResultItem]:
        # Fetch broader candidate pools so RRF has rich overlap to fuse
        candidate_k = max(top_k * 3, 15)
        kw_results = self.keyword_retriever.retrieve(
            query, top_k=candidate_k, min_score=min_keyword_score
        )
        sem_results = self.semantic_retriever.retrieve(
            query, top_k=candidate_k, min_score=min_semantic_score
        )

        candidates: dict[str, _FusedCandidate] = {}

        for rank, item in enumerate(kw_results, start=1):
            rrf = 1.0 / (self.rrf_k + rank)
            cand = candidates.get(item.chunk_id)
            if cand is None:
                candidates[item.chunk_id] = _FusedCandidate(
                    item=item, rrf_score=rrf, keyword_score=item.keyword_score
                )
            else:
                cand.rrf_score += rrf
                cand.keyword_score = item.keyword_score

        for rank, item in enumerate(sem_results, start=1):
            rrf = 1.0 / (self.rrf_k + rank)
            cand = candidates.get(item.chunk_id)
            if cand is None:
                candidates[item.chunk_id] = _FusedCandidate(
                    item=item, rrf_score=rrf, semantic_score=item.semantic_score
                )
            else:
                cand.rrf_score += rrf
                cand.semantic_score = item.semantic_score

        ranked = sorted(
            candidates.values(),
            key=lambda c: c.rrf_score,
            reverse=True,
        )

        results: list[SearchResultItem] = []
        for cand in ranked:
            if cand.rrf_score < min_rrf_score:
                continue
            item = cand.item
            results.append(
                SearchResultItem(
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    document_name=item.document_name,
                    source_file=item.source_file,
                    page_number=item.page_number,
                    excerpt=item.excerpt,
                    score=round(cand.rrf_score, 6),
                    strategy=RetrievalStrategy.HYBRID,
                    keyword_score=cand.keyword_score,
                    semantic_score=cand.semantic_score,
                )
            )
            if len(results) >= top_k:
                break
        return results
