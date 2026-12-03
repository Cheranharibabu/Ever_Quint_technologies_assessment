"""Metadata-preserving recursive text chunker."""

from __future__ import annotations

import hashlib
import re

from src.ingestion.cleaner import clean_text, is_usable_text
from src.ingestion.extractors import ExtractedSegment
from src.models.schemas import ChunkRecord

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_segment_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into overlapping chunks while respecting paragraph and sentence boundaries."""
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
            for sent in sentences:
                if len(sent) <= chunk_size:
                    units.append(sent)
                else:
                    # Hard-wrap extra-long sentences or tables cleanly by words
                    words = sent.split()
                    current = ""
                    for word in words:
                        candidate = f"{current} {word}".strip() if current else word
                        if len(candidate) <= chunk_size:
                            current = candidate
                        else:
                            if current:
                                units.append(current)
                            current = word[:chunk_size] if len(word) > chunk_size else word
                    if current:
                        units.append(current)

    chunks: list[str] = []
    current_chunk = ""
    for unit in units:
        separator = "\n\n" if current_chunk else ""
        candidate = f"{current_chunk}{separator}{unit}"
        if len(candidate) <= chunk_size:
            current_chunk = candidate
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())
                if chunk_overlap > 0:
                    tail = current_chunk[-chunk_overlap:]
                    # Start overlap cleanly at a word boundary when possible
                    space_idx = tail.find(" ")
                    if space_idx != -1 and len(tail) - space_idx > 20:
                        tail = tail[space_idx + 1 :]
                    candidate_with_overlap = f"{tail}\n{unit}".strip()
                    if len(candidate_with_overlap) <= chunk_size:
                        current_chunk = candidate_with_overlap
                    else:
                        current_chunk = unit
                else:
                    current_chunk = unit
            else:
                current_chunk = unit

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


def make_chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    """Create a deterministic, unique chunk identifier."""
    digest = hashlib.sha1(f"{document_id}:{chunk_index}:{text[:120]}".encode("utf-8")).hexdigest()[:12]
    return f"{document_id}_c{chunk_index:04d}_{digest}"


def build_chunks(
    segments: list[ExtractedSegment],
    document_id: str,
    document_name: str,
    source_file: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    min_chunk_chars: int = 40,
) -> list[ChunkRecord]:
    """Clean segments and split them into ChunkRecord objects with preserved provenance."""
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    records: list[ChunkRecord] = []
    chunk_index = 0
    for seg in segments:
        cleaned = clean_text(seg.text)
        if not is_usable_text(cleaned, min_chars=min_chunk_chars):
            continue
        pieces = _split_segment_text(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for piece in pieces:
            if not is_usable_text(piece, min_chars=min_chunk_chars):
                continue
            chunk_id = make_chunk_id(document_id, chunk_index, piece)
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    document_id=document_id,
                    document_name=document_name,
                    source_file=source_file,
                    page_number=seg.page_number,
                    chunk_index=chunk_index,
                    chunk_text=piece,
                    char_count=len(piece),
                )
            )
            chunk_index += 1
    return records
