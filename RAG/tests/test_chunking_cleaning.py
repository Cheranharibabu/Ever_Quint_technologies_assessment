"""Unit tests for text cleaning and metadata-preserving chunking."""

import pytest

from src.ingestion.chunker import build_chunks
from src.ingestion.cleaner import clean_text, is_usable_text
from src.ingestion.extractors import ExtractedSegment


def test_clean_text_repairs_hyphenation_and_strips_noise() -> None:
    raw = "Retriev-\nal augmented\x00   genera-\ntion.\n\n\n\nPage 4 of 12\n   Second   paragraph."
    cleaned = clean_text(raw)
    assert "Retrieval augmented generation." in cleaned
    assert "\x00" not in cleaned
    assert "Page 4 of 12" not in cleaned
    assert "\n\n\n" not in cleaned
    assert "Second paragraph." in cleaned


def test_is_usable_text_filters_empty_or_punctuation_only() -> None:
    assert not is_usable_text("", min_chars=20)
    assert not is_usable_text("... --- !!! ###", min_chars=10)
    assert is_usable_text("Dense vector search retrieves semantically similar passages.", min_chars=20)


def test_build_chunks_preserves_metadata_and_page_numbers() -> None:
    long_p1 = " ".join(f"Sentence number {i} discusses dense passage retrieval." for i in range(18))
    long_p2 = " ".join(f"Page two sentence {i} explains Reciprocal Rank Fusion." for i in range(15))
    segments = [
        ExtractedSegment(text=long_p1, page_number=1),
        ExtractedSegment(text=long_p2, page_number=2),
    ]

    chunks = build_chunks(
        segments=segments,
        document_id="doc_test123",
        document_name="sample_paper",
        source_file="sample_paper.pdf",
        chunk_size=260,
        chunk_overlap=40,
        min_chunk_chars=30,
    )

    assert len(chunks) >= 4
    page_1_chunks = [c for c in chunks if c.page_number == 1]
    page_2_chunks = [c for c in chunks if c.page_number == 2]
    assert page_1_chunks and page_2_chunks
    for idx, chunk in enumerate(chunks):
        assert chunk.document_id == "doc_test123"
        assert chunk.document_name == "sample_paper"
        assert chunk.source_file == "sample_paper.pdf"
        assert chunk.chunk_index == idx
        assert len(chunk.chunk_text) <= 260
        assert chunk.chunk_id.startswith("doc_test123_c")


def test_build_chunks_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="chunk_overlap"):
        build_chunks(
            segments=[ExtractedSegment(text="Valid text content here.", page_number=1)],
            document_id="d1",
            document_name="n1",
            source_file="f1.txt",
            chunk_size=100,
            chunk_overlap=100,
        )
