"""End-to-end incremental document ingestion pipeline."""

from __future__ import annotations

import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.config import Settings
from src.indexing.bm25_store import BM25Store
from src.indexing.embeddings import Embedder
from src.indexing.vector_store import FaissVectorStore
from src.ingestion.chunker import build_chunks
from src.ingestion.extractors import UnsupportedFormatError, extract_document
from src.models.schemas import (
    DocumentRecord,
    IngestionItemResult,
    IngestionResponse,
)
from src.storage.metadata_store import MetadataStore

logger = logging.getLogger("rag.ingestion")


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hash of a file for deduplication."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def make_document_id(source_file: str, file_hash: str) -> str:
    """Generate a deterministic, unique document ID."""
    digest = hashlib.sha1(f"{source_file}:{file_hash}".encode("utf-8")).hexdigest()[:12]
    return f"doc_{digest}"


class IngestionPipeline:
    """Coordinates extraction, cleaning, chunking, deduplication, and persistent indexing."""

    def __init__(
        self,
        settings: Settings,
        metadata_store: MetadataStore,
        vector_store: FaissVectorStore,
        bm25_store: BM25Store,
        embedder: Embedder,
    ) -> None:
        self.settings = settings
        self.metadata_store = metadata_store
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self.embedder = embedder

    def ingest_files(
        self,
        paths: list[Path],
        force_reindex: bool = False,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IngestionResponse:
        """Ingest one or more files incrementally, skipping duplicates unless forced."""
        t0 = time.perf_counter()
        eff_chunk_size = chunk_size or self.settings.chunk_size
        eff_overlap = chunk_overlap if chunk_overlap is not None else self.settings.chunk_overlap

        results: list[IngestionItemResult] = []
        indexed_count = 0
        skipped_count = 0
        failed_count = 0
        total_chunks_added = 0
        index_dirty = False
        rebuilt_required = False

        for path in paths:
            item_t0 = time.perf_counter()
            if not path.exists() or not path.is_file():
                failed_count += 1
                results.append(
                    IngestionItemResult(
                        file_name=path.name,
                        status="failed",
                        elapsed_ms=(time.perf_counter() - item_t0) * 1000,
                        message=f"File not found: {path}",
                    )
                )
                continue

            try:
                file_hash = compute_file_hash(path)
                existing = self.metadata_store.get_document_by_hash(file_hash)
                if existing and not force_reindex:
                    skipped_count += 1
                    results.append(
                        IngestionItemResult(
                            file_name=path.name,
                            document_id=existing.document_id,
                            status="skipped_duplicate",
                            chunks_created=0,
                            page_count=existing.page_count,
                            elapsed_ms=(time.perf_counter() - item_t0) * 1000,
                            message=f"Duplicate of already indexed document '{existing.document_name}'.",
                        )
                    )
                    continue

                if existing and force_reindex:
                    doc_id = existing.document_id
                    rebuilt_required = True
                else:
                    doc_id = make_document_id(path.name, file_hash)

                extraction = extract_document(path)
                chunks = build_chunks(
                    segments=extraction.segments,
                    document_id=doc_id,
                    document_name=path.stem,
                    source_file=path.name,
                    chunk_size=eff_chunk_size,
                    chunk_overlap=eff_overlap,
                    min_chunk_chars=self.settings.min_chunk_chars,
                )

                if not chunks:
                    raise ValueError(
                        "No usable text remained after extraction and cleaning."
                    )

                doc_record = DocumentRecord(
                    document_id=doc_id,
                    document_name=path.stem,
                    source_file=path.name,
                    file_type=extraction.file_type,
                    file_hash=file_hash,
                    file_size_bytes=path.stat().st_size,
                    page_count=extraction.page_count,
                    chunk_count=len(chunks),
                    status="indexed",
                    error_message=None,
                    ingested_at=datetime.now(timezone.utc),
                )
                self.metadata_store.upsert_document(doc_record, chunks)

                if not rebuilt_required:
                    embeddings = self.embedder.encode([c.chunk_text for c in chunks])
                    self.vector_store.add([c.chunk_id for c in chunks], embeddings)

                index_dirty = True
                indexed_count += 1
                total_chunks_added += len(chunks)
                results.append(
                    IngestionItemResult(
                        file_name=path.name,
                        document_id=doc_id,
                        status="indexed",
                        chunks_created=len(chunks),
                        page_count=extraction.page_count,
                        elapsed_ms=(time.perf_counter() - item_t0) * 1000,
                        message="Indexed successfully.",
                    )
                )
            except (UnsupportedFormatError, Exception) as exc:
                logger.exception("Failed to ingest %s", path)
                failed_doc_id = make_document_id(path.name, str(time.time_ns()))
                failed_record = DocumentRecord(
                    document_id=failed_doc_id,
                    document_name=path.stem,
                    source_file=path.name,
                    file_type=path.suffix.lstrip(".").lower() or "unknown",
                    file_hash="",
                    file_size_bytes=path.stat().st_size if path.exists() else 0,
                    page_count=None,
                    chunk_count=0,
                    status="failed",
                    error_message=str(exc),
                    ingested_at=datetime.now(timezone.utc),
                )
                self.metadata_store.upsert_document(failed_record, [])
                failed_count += 1
                results.append(
                    IngestionItemResult(
                        file_name=path.name,
                        document_id=failed_doc_id,
                        status="failed",
                        elapsed_ms=(time.perf_counter() - item_t0) * 1000,
                        message=str(exc),
                    )
                )

        if index_dirty:
            all_chunks = self.metadata_store.get_all_chunks()
            self.bm25_store.rebuild(all_chunks)
            if rebuilt_required:
                self._rebuild_vector_index(all_chunks)

        return IngestionResponse(
            total_files=len(paths),
            indexed_count=indexed_count,
            skipped_count=skipped_count,
            failed_count=failed_count,
            total_chunks_added=total_chunks_added,
            elapsed_ms=(time.perf_counter() - t0) * 1000,
            items=results,
        )

    def delete_document(self, document_id: str) -> bool:
        """Delete a document and rebuild persistent BM25 and FAISS indexes."""
        deleted = self.metadata_store.delete_document(document_id)
        if deleted:
            self.rebuild_all_indexes()
        return deleted

    def rebuild_all_indexes(self) -> int:
        """Rebuild both BM25 and FAISS indexes from persisted chunks."""
        all_chunks = self.metadata_store.get_all_chunks()
        self.bm25_store.rebuild(all_chunks)
        self._rebuild_vector_index(all_chunks)
        return len(all_chunks)

    def _rebuild_vector_index(self, chunks) -> None:
        if not chunks:
            self.vector_store.rebuild([], np.empty((0, 0), dtype=np.float32))
            return
        embeddings = self.embedder.encode([c.chunk_text for c in chunks])
        self.vector_store.rebuild([c.chunk_id for c in chunks], embeddings)
