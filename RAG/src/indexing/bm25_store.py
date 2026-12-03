"""Persistent BM25 keyword index for document chunks."""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.models.schemas import ChunkRecord

logger = logging.getLogger("rag.bm25_store")

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
    }
)


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving technical compound terms and removing common filler words."""
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(text)]
    filtered = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return filtered if filtered else tokens


class BM25Store:
    """Manages a persistent BM25Okapi index over document chunks."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunk_ids: list[str] = []
        self.tokenized_corpus: list[list[str]] = []
        self.bm25: BM25Okapi | None = None
        self._load()

    def _load(self) -> None:
        if self.index_path.exists():
            with self.index_path.open("rb") as f:
                payload = pickle.load(f)
            self.chunk_ids = payload["chunk_ids"]
            self.tokenized_corpus = payload["tokenized_corpus"]
            self.bm25 = (
                BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None
            )
            logger.info("Loaded BM25 index with %d chunks", len(self.chunk_ids))

    def save(self) -> None:
        if self.tokenized_corpus:
            with self.index_path.open("wb") as f:
                pickle.dump(
                    {
                        "chunk_ids": self.chunk_ids,
                        "tokenized_corpus": self.tokenized_corpus,
                    },
                    f,
                )
        elif self.index_path.exists():
            self.index_path.unlink()

    @property
    def size(self) -> int:
        return len(self.chunk_ids)

    def rebuild(self, chunks: list[ChunkRecord]) -> None:
        """Rebuild BM25 index from all active chunks and persist."""
        if not chunks:
            self.chunk_ids = []
            self.tokenized_corpus = []
            self.bm25 = None
            self.save()
            return

        self.chunk_ids = [c.chunk_id for c in chunks]
        self.tokenized_corpus = [tokenize_for_bm25(c.chunk_text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        self.save()

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Return top_k (chunk_id, bm25_score) pairs with positive scores."""
        if self.bm25 is None or not self.chunk_ids:
            return []

        tokens = tokenize_for_bm25(query)
        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        ranked_indices = sorted(
            (i for i, s in enumerate(scores) if s > 0.0),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        return [(self.chunk_ids[i], float(scores[i])) for i in ranked_indices]
