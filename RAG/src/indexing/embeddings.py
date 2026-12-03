"""SentenceTransformer embedding service with model reuse and SQLite disk caching."""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger("rag.embeddings")

_MODEL_REGISTRY: dict[str, object] = {}


class Embedder(Protocol):
    """Protocol for embedding backends (SentenceTransformer or test doubles)."""

    @property
    def dimension(self) -> int: ...

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray: ...


class EmbeddingService:
    """Generates L2-normalized dense embeddings with model reuse and SQLite caching."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_path: Path | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.cache_path = cache_path
        self.batch_size = batch_size
        self._dim: int | None = None
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self._init_cache()

    def _init_cache(self) -> None:
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embedding_cache (
                    cache_key TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )
                """
            )
            conn.commit()

    def _get_model(self):
        if self.model_name not in _MODEL_REGISTRY:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            try:
                _MODEL_REGISTRY[self.model_name] = SentenceTransformer(
                    self.model_name, local_files_only=True
                )
            except Exception:
                _MODEL_REGISTRY[self.model_name] = SentenceTransformer(self.model_name)
        return _MODEL_REGISTRY[self.model_name]

    @property
    def dimension(self) -> int:
        if self._dim is None:
            model = self._get_model()
            self._dim = int(model.get_sentence_embedding_dimension())
        return self._dim

    def _cache_key(self, text: str) -> str:
        return hashlib.sha256(f"{self.model_name}::{text}".encode("utf-8")).hexdigest()

    def encode(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        """Encode texts into float32 L2-normalized embeddings, using cache when available."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        bs = batch_size or self.batch_size
        cached_vectors: dict[int, np.ndarray] = {}
        missing_indices: list[int] = []
        keys = [self._cache_key(t) for t in texts]

        if self.cache_path is not None:
            with sqlite3.connect(self.cache_path) as conn:
                placeholders = ",".join("?" for _ in keys)
                rows = conn.execute(
                    f"SELECT cache_key, dim, vector FROM embedding_cache WHERE cache_key IN ({placeholders})",
                    tuple(keys),
                ).fetchall()
                lookup = {
                    row[0]: np.frombuffer(row[2], dtype=np.float32).reshape(row[1]).copy()
                    for row in rows
                }
                for idx, key in enumerate(keys):
                    if key in lookup:
                        cached_vectors[idx] = lookup[key]
                        if self._dim is None:
                            self._dim = int(lookup[key].shape[0])
                    else:
                        missing_indices.append(idx)
        else:
            missing_indices = list(range(len(texts)))

        if missing_indices:
            model = self._get_model()
            to_encode = [texts[i] for i in missing_indices]
            encoded = model.encode(
                to_encode,
                batch_size=bs,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            ).astype(np.float32)

            if self._dim is None and encoded.shape[0] > 0:
                self._dim = int(encoded.shape[1])

            if self.cache_path is not None:
                with sqlite3.connect(self.cache_path) as conn:
                    conn.executemany(
                        """
                        INSERT OR REPLACE INTO embedding_cache (cache_key, model_name, dim, vector)
                        VALUES (?, ?, ?, ?)
                        """,
                        [
                            (
                                keys[orig_idx],
                                self.model_name,
                                int(encoded[pos].shape[0]),
                                encoded[pos].tobytes(),
                            )
                            for pos, orig_idx in enumerate(missing_indices)
                        ],
                    )
                    conn.commit()

            for pos, orig_idx in enumerate(missing_indices):
                cached_vectors[orig_idx] = encoded[pos]

        result = np.vstack([cached_vectors[i] for i in range(len(texts))]).astype(np.float32)
        return result
