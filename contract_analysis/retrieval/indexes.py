"""In-memory BM25 and vector indexes for clause chunks."""

from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

from contract_analysis.core.models import ChunkTag, ClauseChunk, Document
from contract_analysis.ingestion.chunk_document import margin_line_keys
from contract_analysis.observability.tracer import child_span
from contract_analysis.retrieval.section_index import register_chunk_aliases
from contract_analysis.retrieval.tokenize import tokenize

SEM_CANDIDATE_COUNT = 10
BM25_CANDIDATE_COUNT = 10
DEFAULT_RESULT_COUNT = 5
MAX_TOP_K = 10
RRF_K = 60
MAX_EMBED_SEGMENT_CHARS = 6000


def _normalize_margin_line(line: str) -> str:
    import re

    return re.sub(r"\s+", " ", line.strip().lower())


def _chunk_bm25_document(chunk: ClauseChunk, margin_keys: set[str] | None = None) -> str:
    body = chunk.text
    if margin_keys:
        filtered = [
            line
            for line in chunk.text.splitlines()
            if not (line.strip() and _normalize_margin_line(line) in margin_keys)
        ]
        body = "\n".join(filtered)
    return f"{chunk.heading}\n{body}"


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def _mean_pool(segment_vectors: np.ndarray) -> np.ndarray:
    if segment_vectors.shape[0] == 1:
        return segment_vectors[0]
    pooled = segment_vectors.mean(axis=0)
    norm = np.linalg.norm(pooled)
    if norm == 0:
        return pooled
    return pooled / norm


def segment_text_for_embedding(text: str, max_chars: int = MAX_EMBED_SEGMENT_CHARS) -> list[str]:
    """Split long clause text into segments without breaking mid-token aggressively."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return [stripped]
    segments: list[str] = []
    start = 0
    while start < len(stripped):
        end = min(start + max_chars, len(stripped))
        if end < len(stripped):
            split_at = stripped.rfind(" ", start, end)
            if split_at > start:
                end = split_at
        segment = stripped[start:end].strip()
        if segment:
            segments.append(segment)
        start = end
    return segments or [stripped[:max_chars]]


class ChunkIndexes:
    """Holds BM25, embeddings, and clause navigation structures for one document."""

    def __init__(
        self,
        chunks: list[ClauseChunk],
        *,
        chunk_tags: dict[str, ChunkTag] | None = None,
        embeddings: np.ndarray | None = None,
        semantic_enabled: bool = True,
        margin_keys: set[str] | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("chunks must not be empty")
        self.document_id = chunks[0].document_id
        self.chunks_by_id: dict[str, ClauseChunk] = {c.chunk_id: c for c in chunks}
        self.chunk_order: list[str] = [c.chunk_id for c in chunks]
        self.chunk_tags = chunk_tags or {}
        self.semantic_enabled = semantic_enabled
        self.embeddings = embeddings if embeddings is not None else np.zeros((0, 0))

        self.section_to_chunk_ids: dict[str, list[str]] = {}
        self.children_by_parent: dict[str, list[str]] = {}
        with child_span("Clause Index", metadata={"chunk_count": len(chunks)}) as span:
            for chunk in chunks:
                register_chunk_aliases(chunk, self.section_to_chunk_ids)
                if chunk.parent_section_id:
                    self.children_by_parent.setdefault(chunk.parent_section_id, [])
                    if chunk.chunk_id not in self.children_by_parent[chunk.parent_section_id]:
                        self.children_by_parent[chunk.parent_section_id].append(chunk.chunk_id)
            span.set_outputs(
                {
                    "section_key_count": len(self.section_to_chunk_ids),
                    "parent_section_count": len(self.children_by_parent),
                }
            )

        self._margin_keys = margin_keys
        with child_span(
            "BM25 Index",
            metadata={"chunk_count": len(chunks), "margin_filtering": bool(margin_keys)},
        ) as span:
            tokenized = [tokenize(_chunk_bm25_document(c, margin_keys)) for c in chunks]
            self._bm25 = BM25Okapi(tokenized)
            self._bm25_corpus = tokenized
            span.set_outputs(
                {
                    "document_count": len(tokenized),
                    "total_token_count": sum(len(t) for t in tokenized),
                }
            )

    def bm25_scores(self, query: str, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked: list[tuple[str, float]] = []
        for chunk_id, score in zip(self.chunk_order, scores, strict=True):
            if allowed_ids is not None and chunk_id not in allowed_ids:
                continue
            ranked.append((chunk_id, float(score)))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked

    def semantic_scores(
        self,
        query_vector: np.ndarray,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if not self.semantic_enabled or self.embeddings.size == 0:
            return []
        if query_vector.ndim != 1:
            raise ValueError("query_vector must be one-dimensional")
        sims = self.embeddings @ query_vector
        ranked: list[tuple[str, float]] = []
        for idx, chunk_id in enumerate(self.chunk_order):
            if allowed_ids is not None and chunk_id not in allowed_ids:
                continue
            ranked.append((chunk_id, float(sims[idx])))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked


def margin_keys_for_document(document: Document) -> set[str]:
    """Combine repeated header and footer keys for BM25 exclusion."""
    headers, footers = margin_line_keys(document)
    return headers | footers