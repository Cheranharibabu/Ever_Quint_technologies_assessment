"""Shared pytest fixtures including deterministic local embedder and sample multi-format files."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf
import numpy as np
import pytest
from docx import Document as DocxDocument

from src.config import Settings
from src.container import AppContainer, build_container
from src.indexing.bm25_store import tokenize_for_bm25
from src.models.schemas import SearchResultItem


class DeterministicTestEmbedder:
    """Fast deterministic n-gram hashing embedder for offline unit & API tests."""

    def __init__(self, dim: int = 128) -> None:
        self._dim = dim

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = tokenize_for_bm25(text)
            if not tokens:
                tokens = re.findall(r"\w+", text.lower()) or ["empty"]
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self._dim
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[row_idx, bucket] += sign
            norm = np.linalg.norm(vectors[row_idx])
            if norm > 0:
                vectors[row_idx] /= norm
        return vectors


class FakeReranker:
    """Deterministic reranker boosting chunks that share exact query words."""

    def rerank(
        self, query: str, results: list[SearchResultItem], top_k: int
    ) -> list[SearchResultItem]:
        q_terms = set(tokenize_for_bm25(query))
        reranked = []
        for item in results:
            c_terms = set(tokenize_for_bm25(item.excerpt))
            overlap = float(len(q_terms & c_terms))
            reranked.append(
                item.model_copy(
                    update={"rerank_score": overlap, "score": overlap + item.score * 0.01}
                )
            )
        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_k]


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    cfg = Settings(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        raw_docs_dir=tmp_path / "data" / "raw",
        storage_dir=tmp_path / "data" / "storage",
        eval_dir=tmp_path / "evaluation",
        chunk_size=300,
        chunk_overlap=50,
        min_semantic_score=0.05,
        llm_provider="ollama",
        openai_api_key="",
    )
    cfg.ensure_directories()
    return cfg


@pytest.fixture()
def test_container(test_settings: Settings) -> AppContainer:
    return build_container(
        settings=test_settings,
        embedder=DeterministicTestEmbedder(dim=128),
        reranker=FakeReranker(),
    )


@pytest.fixture()
def sample_files(tmp_path: Path) -> dict[str, Path]:
    docs_dir = tmp_path / "samples"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Multi-page PDF
    pdf_path = docs_dir / "rag_architecture.pdf"
    pdf = pymupdf.open()
    page1 = pdf.new_page()
    page1.insert_text(
        (72, 72),
        "Retrieval-Augmented Generation (RAG) combines parametric neural memory with "
        "non-parametric dense vector indices to reduce hallucinations in knowledge-intensive tasks.",
    )
    page2 = pdf.new_page()
    page2.insert_text(
        (72, 72),
        "Hybrid retrieval merges Okapi BM25 lexical matching with semantic FAISS cosine similarity "
        "using Reciprocal Rank Fusion (RRF) so both exact acronyms and paraphrases rank highly.",
    )
    pdf.save(str(pdf_path))
    pdf.close()

    # 2. DOCX
    docx_path = docs_dir / "evaluation_guide.docx"
    doc = DocxDocument()
    doc.add_heading("Evaluation Metrics Guide", level=1)
    doc.add_paragraph(
        "Information retrieval quality is measured using Precision@K, Recall@K, Mean Reciprocal Rank (MRR), "
        "and Hit Rate@K against ground-truth relevant documents."
    )
    doc.add_paragraph(
        "Summary quality is evaluated automatically using ROUGE-1, ROUGE-2, and ROUGE-L F1 scores "
        "alongside structured human evaluation for factual accuracy and readability."
    )
    doc.save(str(docx_path))

    # 3. TXT
    txt_path = docs_dir / "bm25_notes.txt"
    txt_path.write_text(
        "Okapi BM25 is a probabilistic ranking function based on term frequency saturation "
        "controlled by k1 and document length normalization controlled by parameter b.",
        encoding="utf-8",
    )

    # 4. MD
    md_path = docs_dir / "chunking_best_practices.md"
    md_path.write_text(
        "# Chunking Best Practices\n\n"
        "Overlapping recursive chunking preserves sentence continuity across boundaries while "
        "retaining document_id, source_file, and PDF page_number metadata for accurate citations.",
        encoding="utf-8",
    )

    # 5. CSV
    csv_path = docs_dir / "models_catalog.csv"
    csv_path.write_text(
        "model_name,provider,context_window,notes\n"
        "llama3.2,ollama,128000,Local inference without external API key\n"
        "gpt-4o-mini,openai,128000,Fast cloud reasoning model configured via OPENAI_API_KEY\n",
        encoding="utf-8",
    )

    return {
        "pdf": pdf_path,
        "docx": docx_path,
        "txt": txt_path,
        "md": md_path,
        "csv": csv_path,
    }
