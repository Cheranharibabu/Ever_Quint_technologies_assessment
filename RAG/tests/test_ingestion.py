"""Unit tests for multi-format extraction, deduplication, persistence, and error handling."""

from pathlib import Path

import pytest

from src.ingestion.extractors import UnsupportedFormatError, extract_document


def test_extract_all_supported_formats(sample_files: dict[str, Path]) -> None:
    pdf_res = extract_document(sample_files["pdf"])
    assert pdf_res.file_type == "pdf"
    assert pdf_res.page_count == 2
    assert pdf_res.segments[0].page_number == 1
    assert pdf_res.segments[1].page_number == 2

    docx_res = extract_document(sample_files["docx"])
    assert docx_res.file_type == "docx"
    assert "Precision@K" in docx_res.segments[0].text

    txt_res = extract_document(sample_files["txt"])
    assert "Okapi BM25" in txt_res.segments[0].text

    md_res = extract_document(sample_files["md"])
    assert "Overlapping recursive chunking" in md_res.segments[0].text

    csv_res = extract_document(sample_files["csv"])
    assert "llama3.2" in csv_res.segments[0].text
    assert "gpt-4o-mini" in csv_res.segments[0].text


def test_extract_unsupported_format_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "binary.xyz"
    bad_file.write_text("dummy", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        extract_document(bad_file)


def test_incremental_ingestion_deduplication_and_deletion(
    test_container, sample_files: dict[str, Path], tmp_path: Path
) -> None:
    all_paths = list(sample_files.values())
    first_run = test_container.ingestion_pipeline.ingest_files(all_paths)
    assert first_run.indexed_count == 5
    assert first_run.failed_count == 0
    assert first_run.total_chunks_added >= 5
    assert test_container.vector_store.size == first_run.total_chunks_added
    assert test_container.bm25_store.size == first_run.total_chunks_added

    # Re-ingesting identical files should skip duplicates
    dup_run = test_container.ingestion_pipeline.ingest_files(all_paths)
    assert dup_run.indexed_count == 0
    assert dup_run.skipped_count == 5

    # Empty/unusable file should fail gracefully without breaking indexed docs
    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\n  ", encoding="utf-8")
    err_run = test_container.ingestion_pipeline.ingest_files([empty_txt])
    assert err_run.failed_count == 1
    assert err_run.items[0].status == "failed"

    # Deleting a document updates metadata, FAISS, and BM25 stores
    docs = [d for d in test_container.metadata_store.list_documents() if d.status == "indexed"]
    target_id = docs[0].document_id
    deleted = test_container.ingestion_pipeline.delete_document(target_id)
    assert deleted is True
    remaining_chunks = test_container.metadata_store.get_all_chunks()
    assert test_container.vector_store.size == len(remaining_chunks)
    assert test_container.bm25_store.size == len(remaining_chunks)
