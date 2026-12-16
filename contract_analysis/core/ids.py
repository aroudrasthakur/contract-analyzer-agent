"""Deterministic identifier helpers."""

from __future__ import annotations

import hashlib
from typing import Any


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 of raw bytes (document_id)."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    """Hash a file on disk without loading it entirely into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def stable_id(prefix: str, *parts: Any) -> str:
    """
    Return ``{prefix}_{16-char-hex}`` from SHA-256 of NUL-joined string parts.

    Parts are converted with ``str()``; use stable literal inputs for reproducibility.
    """
    if not prefix or not prefix.replace("_", "").isalnum():
        raise ValueError("prefix must be a non-empty alphanumeric identifier")
    joined = "\0".join(str(p) for p in parts)
    digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"