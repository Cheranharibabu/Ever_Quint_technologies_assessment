"""BM25 keyword retrieval module."""

from __future__ import annotations

from src.indexing.bm25_store import BM25Store
from src.models.schemas import RetrievalStrategy, SearchResultItem
from src.storage.metadata_store import MetadataStore


class KeywordRetriever:
    """Retrieves chunks using BM25 term matching with minimum score filtering."""

    def __init__(self, bm25_store: BM25Store, metadata_store: MetadataStore) -> None:
        self.bm25_store = bm25_store
        self.metadata_store = metadata_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchResultItem]:
        raw_hits = self.bm25_store.search(query, top_k=top_k * 2)
        filtered = [(cid, score) for cid, score in raw_hits if score > min_score][:top_k]
        if not filtered:
            return []

        chunks = self.metadata_store.get_chunks_by_ids([cid for cid, _ in filtered])
        results: list[SearchResultItem] = []
        for cid, score in filtered:
            chunk = chunks.get(cid)
            if not chunk:
                continue
            results.append(
                SearchResultItem(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_name=chunk.document_name,
                    source_file=chunk.source_file,
                    page_number=chunk.page_number,
                    excerpt=chunk.chunk_text,
                    score=round(score, 6),
                    strategy=RetrievalStrategy.KEYWORD,
                    keyword_score=round(score, 6),
                )
            )
        return results
