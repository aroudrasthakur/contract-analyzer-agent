"""BM25 tokenization preserving legal identifiers and monetary tokens."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(
    r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)*(?:\([a-zA-Z0-9]+\))?|§|\$[\d,]+(?:\.\d+)?"
)


def tokenize(text: str) -> list[str]:
    """Lowercase tokens for consistent BM25 indexing and queries."""
    return [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]


def normalize_query(query: str) -> str:
    """Collapse whitespace for stable cache keys."""
    return re.sub(r"\s+", " ", query.strip().lower())