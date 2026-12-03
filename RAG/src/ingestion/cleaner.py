"""Text cleaning and normalization utilities for extracted document content."""

from __future__ import annotations

import re
import unicodedata

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_LINEBREAK_RE = re.compile(r"(\w)-\s*\n\s*(\w)")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]{2,}")
_PAGE_NUMBER_ONLY_RE = re.compile(r"^\s*(?:page\s*)?\d+\s*(?:of\s*\d+)?\s*$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalize unicode, fix broken hyphenated line wraps, and collapse noisy whitespace."""
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Join words split across PDF line breaks (e.g., "retriev-\nal" -> "retrieval")
    text = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)

    cleaned_lines: list[str] = []
    for raw_line in text.split("\n"):
        line = _MULTI_SPACE_RE.sub(" ", raw_line).strip()
        if not line:
            cleaned_lines.append("")
            continue
        if _PAGE_NUMBER_ONLY_RE.match(line):
            continue
        cleaned_lines.append(line)

    normalized = "\n".join(cleaned_lines)
    normalized = _MULTI_NEWLINE_RE.sub("\n\n", normalized)
    return normalized.strip()


def is_usable_text(text: str, min_chars: int = 40) -> bool:
    """Return True if cleaned text contains enough alphanumeric content to be useful."""
    if not text or len(text) < min_chars:
        return False
    alnum_count = sum(1 for ch in text if ch.isalnum())
    return alnum_count >= max(15, min_chars // 3)
