"""Dense embedding semantic retrieval module."""

from __future__ import annotations

from src.indexing.embeddings import Embedder
from src.indexing.vector_store import FaissVectorStore
from src.models.schemas import RetrievalStrategy, SearchResultItem
from src.storage.metadata_store import MetadataStore


class SemanticRetriever:
    """Retrieves chunks by cosine similarity in dense embedding space."""

    def __init__(
        self,
        embedder: Embedder,
        vector_store: FaissVectorStore,
        metadata_store: MetadataStore,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.metadata_store = metadata_store

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.25,
    ) -> list[SearchResultItem]:
        if self.vector_store.size == 0 or not query.strip():
            return []

        query_vec = self.embedder.encode([query])[0]
        raw_hits = self.vector_store.search(query_vec, top_k=top_k * 2)
        filtered = [(cid, score) for cid, score in raw_hits if score >= min_score][:top_k]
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
                    strategy=RetrievalStrategy.SEMANTIC,
                    semantic_score=round(score, 6),
                )
            )
        return results
