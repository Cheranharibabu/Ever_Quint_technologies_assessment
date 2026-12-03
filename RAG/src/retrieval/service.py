"""Unified retrieval service supporting Keyword, Semantic, Hybrid, Reranking, and Suggestions."""

from __future__ import annotations

import time
from typing import Optional

from src.config import Settings
from src.models.schemas import RetrievalStrategy, SearchResponse, SearchResultItem
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.reranker import Reranker
from src.retrieval.semantic_retriever import SemanticRetriever
from src.storage.metadata_store import MetadataStore


DEFAULT_QUERY_SUGGESTIONS = [
    "How does Retrieval-Augmented Generation reduce hallucinations?",
    "Compare BM25 keyword retrieval with dense vector semantic search.",
    "What is Reciprocal Rank Fusion and why is it used in hybrid search?",
    "How do cross-encoder rerankers improve retrieval precision?",
    "What chunking strategies preserve context in long documents?",
    "How are RAG systems evaluated using ROUGE, MRR, and Precision@K?",
]


class RetrievalService:
    """High-level search orchestrator dispatching across retrieval strategies."""

    def __init__(
        self,
        settings: Settings,
        keyword_retriever: KeywordRetriever,
        semantic_retriever: SemanticRetriever,
        hybrid_retriever: HybridRetriever,
        metadata_store: MetadataStore,
        reranker: Optional[Reranker] = None,
    ) -> None:
        self.settings = settings
        self.keyword_retriever = keyword_retriever
        self.semantic_retriever = semantic_retriever
        self.hybrid_retriever = hybrid_retriever
        self.metadata_store = metadata_store
        self.reranker = reranker

    def search(
        self,
        query: str,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID,
        top_k: int = 5,
        min_score: float | None = None,
        use_reranker: bool = False,
    ) -> SearchResponse:
        t0 = time.perf_counter()
        fetch_k = top_k * 2 if (use_reranker and self.reranker is not None) else top_k

        if strategy == RetrievalStrategy.KEYWORD:
            threshold = (
                min_score if min_score is not None else self.settings.min_keyword_score
            )
            items = self.keyword_retriever.retrieve(
                query, top_k=fetch_k, min_score=threshold
            )
        elif strategy == RetrievalStrategy.SEMANTIC:
            threshold = (
                min_score if min_score is not None else self.settings.min_semantic_score
            )
            items = self.semantic_retriever.retrieve(
                query, top_k=fetch_k, min_score=threshold
            )
        else:
            items = self.hybrid_retriever.retrieve(
                query,
                top_k=fetch_k,
                min_keyword_score=self.settings.min_keyword_score,
                min_semantic_score=self.settings.min_semantic_score,
                min_rrf_score=min_score if min_score is not None else 0.0,
            )

        if use_reranker and self.reranker is not None and items:
            items = self.reranker.rerank(query, items, top_k=top_k)
        else:
            items = items[:top_k]

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return SearchResponse(
            query=query,
            strategy=strategy,
            top_k=top_k,
            total_results=len(items),
            elapsed_ms=round(elapsed_ms, 2),
            results=items,
        )

    def get_suggestions(self) -> list[str]:
        """Generate dynamic query suggestions from indexed documents plus curated defaults."""
        docs = [d for d in self.metadata_store.list_documents() if d.status == "indexed"]
        suggestions: list[str] = []
        for doc in docs[:4]:
            clean_title = doc.document_name.replace("_", " ").replace("-", " ").strip()
            if clean_title:
                suggestions.append(f"Summarize the key findings in {clean_title}")
        for base in DEFAULT_QUERY_SUGGESTIONS:
            if base not in suggestions:
                suggestions.append(base)
        return suggestions[:8]
