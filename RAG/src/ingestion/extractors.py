"""Format-specific document text extractors preserving page numbers where available."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pymupdf
from docx import Document as DocxDocument


@dataclass
class ExtractedSegment:
    """A logical text segment (such as a PDF page or whole document) with metadata."""

    text: str
    page_number: Optional[int] = None


@dataclass
class ExtractionResult:
    """Extracted segments and document-level statistics."""

    segments: list[ExtractedSegment]
    page_count: Optional[int]
    file_type: str


class UnsupportedFormatError(ValueError):
    """Raised when attempting to ingest an unsupported file format."""


def _read_text_with_fallback(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def extract_pdf(path: Path) -> ExtractionResult:
    """Extract text page by page from PDF using PyMuPDF."""
    segments: list[ExtractedSegment] = []
    with pymupdf.open(path) as pdf:
        page_count = len(pdf)
        for idx, page in enumerate(pdf, start=1):
            text = page.get_text("text") or ""
            if text.strip():
                segments.append(ExtractedSegment(text=text, page_number=idx))
    return ExtractionResult(segments=segments, page_count=page_count, file_type="pdf")


def extract_docx(path: Path) -> ExtractionResult:
    """Extract paragraphs and table text from DOCX."""
    doc = DocxDocument(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text and para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    joined = "\n".join(parts)
    segments = [ExtractedSegment(text=joined, page_number=None)] if joined.strip() else []
    return ExtractionResult(segments=segments, page_count=None, file_type="docx")


def extract_txt_or_md(path: Path, file_type: str) -> ExtractionResult:
    """Extract text from plain text or markdown files."""
    text = _read_text_with_fallback(path)
    segments = [ExtractedSegment(text=text, page_number=None)] if text.strip() else []
    return ExtractionResult(segments=segments, page_count=None, file_type=file_type)


def extract_csv(path: Path) -> ExtractionResult:
    """Extract CSV rows as readable key-value records preserving tabular context."""
    raw = _read_text_with_fallback(path)
    lines = raw.splitlines()
    if not lines:
        return ExtractionResult(segments=[], page_count=None, file_type="csv")

    reader = csv.DictReader(lines)
    rows_text: list[str] = []
    if reader.fieldnames:
        for idx, row in enumerate(reader, start=1):
            fields = [
                f"{k.strip()}: {v.strip()}"
                for k, v in row.items()
                if k and v and str(v).strip()
            ]
            if fields:
                rows_text.append(f"Row {idx} | " + " ; ".join(fields))
    else:
        plain_reader = csv.reader(lines)
        for idx, row in enumerate(plain_reader, start=1):
            cells = [c.strip() for c in row if c and c.strip()]
            if cells:
                rows_text.append(f"Row {idx} | " + " ; ".join(cells))

    joined = "\n".join(rows_text)
    segments = [ExtractedSegment(text=joined, page_number=None)] if joined.strip() else []
    return ExtractionResult(segments=segments, page_count=None, file_type="csv")


def extract_document(path: Path) -> ExtractionResult:
    """Dispatch extraction by file extension."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix == ".docx":
        return extract_docx(path)
    if suffix == ".txt":
        return extract_txt_or_md(path, "txt")
    if suffix == ".md":
        return extract_txt_or_md(path, "md")
    if suffix == ".csv":
        return extract_csv(path)
    raise UnsupportedFormatError(
        f"Unsupported file format '{suffix}'. Supported: .pdf, .docx, .txt, .csv, .md"
    )
