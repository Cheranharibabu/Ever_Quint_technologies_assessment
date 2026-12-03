"""SQLite-backed persistent metadata and chunk store."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

from src.models.schemas import ChunkRecord, DocumentRecord


class MetadataStore:
    """Manages persistent document and chunk metadata in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    document_name TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    page_count INTEGER,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    error_message TEXT,
                    ingested_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
                CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source_file);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_name TEXT NOT NULL,
                    source_file TEXT NOT NULL,
                    page_number INTEGER,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    char_count INTEGER NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id);
                """
            )

    def get_document_by_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_hash = ? AND status = 'indexed' LIMIT 1",
                (file_hash,),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            return self._row_to_document(row) if row else None

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY ingested_at DESC"
            ).fetchall()
            return [self._row_to_document(row) for row in rows]

    def upsert_document(
        self, doc: DocumentRecord, chunks: list[ChunkRecord]
    ) -> None:
        """Persist a document and its chunks atomically, replacing prior chunks if re-ingesting."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM chunks WHERE document_id = ?",
                (doc.document_id,),
            )
            conn.execute(
                """
                INSERT INTO documents (
                    document_id, document_name, source_file, file_type,
                    file_hash, file_size_bytes, page_count, chunk_count,
                    status, error_message, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    document_name = excluded.document_name,
                    source_file = excluded.source_file,
                    file_type = excluded.file_type,
                    file_hash = excluded.file_hash,
                    file_size_bytes = excluded.file_size_bytes,
                    page_count = excluded.page_count,
                    chunk_count = excluded.chunk_count,
                    status = excluded.status,
                    error_message = excluded.error_message,
                    ingested_at = excluded.ingested_at
                """,
                (
                    doc.document_id,
                    doc.document_name,
                    doc.source_file,
                    doc.file_type,
                    doc.file_hash,
                    doc.file_size_bytes,
                    doc.page_count,
                    doc.chunk_count,
                    doc.status,
                    doc.error_message,
                    doc.ingested_at.isoformat(),
                ),
            )
            if chunks:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, document_id, document_name, source_file,
                        page_number, chunk_index, chunk_text, char_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            c.chunk_id,
                            c.document_id,
                            c.document_name,
                            c.source_file,
                            c.page_number,
                            c.chunk_index,
                            c.chunk_text,
                            c.char_count,
                        )
                        for c in chunks
                    ],
                )

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
            return cur.rowcount > 0

    def get_all_chunks(self) -> list[ChunkRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks ORDER BY document_id, chunk_index"
            ).fetchall()
            return [self._row_to_chunk(row) for row in rows]

    def get_chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, ChunkRecord]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                tuple(chunk_ids),
            ).fetchall()
            return {row["chunk_id"]: self._row_to_chunk(row) for row in rows}

    def get_chunks_by_document(self, document_id: str) -> list[ChunkRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (document_id,),
            ).fetchall()
            return [self._row_to_chunk(row) for row in rows]

    def get_stats(self) -> dict:
        with self._connect() as conn:
            indexed = conn.execute(
                "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'indexed'"
            ).fetchone()["cnt"]
            failed = conn.execute(
                "SELECT COUNT(*) AS cnt FROM documents WHERE status = 'failed'"
            ).fetchone()["cnt"]
            chunks = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()["cnt"]
            last_row = conn.execute(
                "SELECT ingested_at FROM documents WHERE status = 'indexed' ORDER BY ingested_at DESC LIMIT 1"
            ).fetchone()
            return {
                "indexed_documents": indexed,
                "failed_documents": failed,
                "total_chunks": chunks,
                "last_ingested_at": (
                    datetime.fromisoformat(last_row["ingested_at"])
                    if last_row
                    else None
                ),
            }

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        ingested_at = datetime.fromisoformat(row["ingested_at"])
        if ingested_at.tzinfo is None:
            ingested_at = ingested_at.replace(tzinfo=timezone.utc)
        return DocumentRecord(
            document_id=row["document_id"],
            document_name=row["document_name"],
            source_file=row["source_file"],
            file_type=row["file_type"],
            file_hash=row["file_hash"],
            file_size_bytes=row["file_size_bytes"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            status=row["status"],
            error_message=row["error_message"],
            ingested_at=ingested_at,
        )

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        return ChunkRecord(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            document_name=row["document_name"],
            source_file=row["source_file"],
            page_number=row["page_number"],
            chunk_index=row["chunk_index"],
            chunk_text=row["chunk_text"],
            char_count=row["char_count"],
        )
