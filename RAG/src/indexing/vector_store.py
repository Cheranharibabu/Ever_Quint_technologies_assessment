"""Persistent FAISS vector store for chunk embeddings."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import faiss
import numpy as np

logger = logging.getLogger("rag.vector_store")


class FaissVectorStore:
    """Manages an L2-normalized FAISS IndexFlatIP persisted alongside chunk ID mappings."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self.ids_path = index_path.with_suffix(".ids.json")
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index: faiss.IndexFlatIP | None = None
        self.chunk_ids: list[str] = []
        self._load()

    def _load(self) -> None:
        if self.index_path.exists() and self.ids_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.chunk_ids = json.loads(self.ids_path.read_text(encoding="utf-8"))
            logger.info("Loaded FAISS index with %d vectors", len(self.chunk_ids))

    def save(self) -> None:
        if self.index is not None:
            faiss.write_index(self.index, str(self.index_path))
            self.ids_path.write_text(
                json.dumps(self.chunk_ids), encoding="utf-8"
            )
        else:
            if self.index_path.exists():
                self.index_path.unlink()
            if self.ids_path.exists():
                self.ids_path.unlink()

    @property
    def size(self) -> int:
        return len(self.chunk_ids)

    def add(self, chunk_ids: list[str], embeddings: np.ndarray) -> None:
        """Append new chunk vectors incrementally and persist."""
        if not chunk_ids:
            return
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunk_ids):
            raise ValueError("Embeddings shape must match chunk_ids length")

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        dim = vectors.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatIP(dim)
        elif self.index.d != dim:
            raise ValueError(
                f"Embedding dimension mismatch: index={self.index.d}, new={dim}"
            )

        self.index.add(vectors)
        self.chunk_ids.extend(chunk_ids)
        self.save()

    def rebuild(self, chunk_ids: list[str], embeddings: np.ndarray) -> None:
        """Rebuild the entire FAISS index from scratch (used after deletions or re-indexing)."""
        if not chunk_ids:
            self.index = None
            self.chunk_ids = []
            self.save()
            return
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)
        self.chunk_ids = list(chunk_ids)
        self.save()

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top_k (chunk_id, cosine_similarity) pairs sorted descending."""
        if self.index is None or not self.chunk_ids:
            return []

        k = min(top_k, len(self.chunk_ids))
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        faiss.normalize_L2(q)
        scores, indices = self.index.search(q, k)

        results: list[tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.chunk_ids):
                results.append((self.chunk_ids[idx], float(score)))
        return results
