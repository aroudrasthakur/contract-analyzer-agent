"""Async retrieval service with hybrid RRF search and budgeting."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from contract_analysis.core.models import ChunkTag, ClauseChunk, Document, RankedChunk, SearchFilters
from contract_analysis.retrieval.indexes import (
    BM25_CANDIDATE_COUNT,
    DEFAULT_RESULT_COUNT,
    MAX_TOP_K,
    RRF_K,
    SEM_CANDIDATE_COUNT,
    ChunkIndexes,
    margin_keys_for_document,
    segment_text_for_embedding,
    _l2_normalize,
    _mean_pool,
)
from contract_analysis.retrieval.runtime_protocol import RetrievalRuntime
from contract_analysis.retrieval.section_index import canonicalize_section_id
from contract_analysis.retrieval.tokenize import normalize_query

SearchMode = Literal["hybrid", "semantic", "keyword"]


@dataclass
class RetrievalService:
    """Per-contract in-memory retrieval indexes."""

    indexes: ChunkIndexes
    runtime: RetrievalRuntime
    mode: SearchMode = "hybrid"
    _cache: dict[str, list[RankedChunk]] = field(default_factory=dict)
    semantic_degraded: bool = False

    @property
    def document_id(self) -> str:
        return self.indexes.document_id

    async def search(
        self,
        query: str,
        top_k: int = DEFAULT_RESULT_COUNT,
        filters: SearchFilters | None = None,
        task_id: str = "",
    ) -> list[RankedChunk]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if top_k > MAX_TOP_K:
            top_k = MAX_TOP_K

        self.runtime.reserve_retrieval_call(task_id)
        filters = filters or SearchFilters()
        cache_key = self._cache_key(query, top_k, filters, self._effective_mode())
        if cache_key in self._cache:
            return list(self._cache[cache_key])

        allowed = self._apply_filters(filters)
        if allowed is not None and not allowed:
            self._cache[cache_key] = []
            return []

        results = await self._search_uncached(query, top_k, allowed)
        self._cache[cache_key] = results
        return list(results)

    async def lookup_clause(self, section_id: str, task_id: str = "") -> list[ClauseChunk]:
        self.runtime.reserve_retrieval_call(task_id)
        keys = canonicalize_section_id(section_id)
        chunk_ids: list[str] = []
        seen: set[str] = set()
        for key in keys:
            for chunk_id in self.indexes.section_to_chunk_ids.get(key, []):
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    chunk_ids.append(chunk_id)
        return [self.indexes.chunks_by_id[cid] for cid in chunk_ids]

    async def get_chunk(self, chunk_id: str, task_id: str = "") -> ClauseChunk:
        self.runtime.reserve_retrieval_call(task_id)
        try:
            return self.indexes.chunks_by_id[chunk_id]
        except KeyError as exc:
            raise KeyError(f"Unknown chunk_id: {chunk_id}") from exc

    def is_cached(
        self,
        query: str,
        top_k: int = DEFAULT_RESULT_COUNT,
        filters: SearchFilters | None = None,
        *,
        mode: SearchMode | None = None,
    ) -> bool:
        """Whether an identical search would be served from this contract's result cache."""
        top_k = min(max(top_k, 1), MAX_TOP_K)
        effective = self._effective_mode_for(mode or self.mode)
        return self._cache_key(query, top_k, filters or SearchFilters(), effective) in self._cache

    def _effective_mode(self) -> SearchMode:
        return self._effective_mode_for(self.mode)

    def _effective_mode_for(self, mode: SearchMode) -> SearchMode:
        if self.semantic_degraded and mode in ("hybrid", "semantic"):
            return "keyword"
        return mode

    def _cache_key(self, query: str, top_k: int, filters: SearchFilters, mode: SearchMode) -> str:
        payload = {
            "document_id": self.document_id,
            "query": normalize_query(query),
            "top_k": top_k,
            "mode": mode,
            "filters": filters.model_dump(mode="json"),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        return digest

    def _apply_filters(self, filters: SearchFilters) -> set[str] | None:
        if not any(
            [
                filters.section_ids,
                filters.page_numbers,
                filters.rule_ids,
                filters.agent_roles,
            ]
        ):
            return None

        candidates = set(self.indexes.chunk_order)
        if filters.section_ids:
            section_allowed: set[str] = set()
            for sid in filters.section_ids:
                for key in canonicalize_section_id(sid):
                    section_allowed.update(self.indexes.section_to_chunk_ids.get(key, []))
            candidates &= section_allowed

        if filters.page_numbers:
            pages = set(filters.page_numbers)
            candidates &= {
                cid
                for cid in candidates
                if pages.intersection(self.indexes.chunks_by_id[cid].page_numbers)
            }

        if filters.rule_ids:
            rule_set = set(filters.rule_ids)
            candidates &= {
                cid
                for cid in candidates
                if (tag := self.indexes.chunk_tags.get(cid)) is not None
                and rule_set.intersection(tag.rule_ids)
            }

        if filters.agent_roles:
            roles = set(filters.agent_roles)
            candidates &= {
                cid
                for cid in candidates
                if (tag := self.indexes.chunk_tags.get(cid)) is not None
                and roles.intersection(tag.agent_roles)
            }

        return candidates

    async def _search_uncached(
        self,
        query: str,
        top_k: int,
        allowed: set[str] | None,
    ) -> list[RankedChunk]:
        mode = self._effective_mode()
        sem_ranked: list[tuple[str, float]] = []
        kw_ranked: list[tuple[str, float]] = []

        if mode in ("hybrid", "keyword"):
            kw_ranked = self.indexes.bm25_scores(query, allowed)[:BM25_CANDIDATE_COUNT]

        if mode in ("hybrid", "semantic") and self.indexes.semantic_enabled:
            query_vectors = await self.runtime.embed_texts([query], task_id=None)
            qvec = np.asarray(query_vectors[0], dtype=np.float64)
            norm = np.linalg.norm(qvec)
            if norm > 0:
                qvec = qvec / norm
            sem_ranked = self.indexes.semantic_scores(qvec, allowed)[:SEM_CANDIDATE_COUNT]

        if mode == "semantic" and not sem_ranked:
            return []

        if mode == "keyword":
            return self._rank_from_single(kw_ranked, top_k, use_vector=False)

        if mode == "semantic":
            return self._rank_from_single(sem_ranked, top_k, use_vector=True)

        return self._rrf_merge(sem_ranked, kw_ranked, top_k)

    def _rank_from_single(
        self,
        ranked: list[tuple[str, float]],
        top_k: int,
        *,
        use_vector: bool,
    ) -> list[RankedChunk]:
        output: list[RankedChunk] = []
        for rank_idx, (chunk_id, score) in enumerate(ranked[:top_k], start=1):
            chunk = self.indexes.chunks_by_id[chunk_id]
            output.append(
                RankedChunk(
                    chunk=chunk,
                    score=score,
                    keyword_score=0.0 if use_vector else score,
                    vector_score=score if use_vector else 0.0,
                    rank=rank_idx,
                )
            )
        return output

    def _rrf_merge(
        self,
        sem_ranked: list[tuple[str, float]],
        kw_ranked: list[tuple[str, float]],
        top_k: int,
    ) -> list[RankedChunk]:
        sem_rank = {cid: i + 1 for i, (cid, _) in enumerate(sem_ranked)}
        kw_rank = {cid: i + 1 for i, (cid, _) in enumerate(kw_ranked)}
        sem_score = {cid: s for cid, s in sem_ranked}
        kw_score = {cid: s for cid, s in kw_ranked}

        all_ids = set(sem_rank) | set(kw_rank)
        fused: list[tuple[str, float]] = []
        for chunk_id in all_ids:
            rrf = 0.0
            if chunk_id in sem_rank:
                rrf += 1.0 / (RRF_K + sem_rank[chunk_id])
            if chunk_id in kw_rank:
                rrf += 1.0 / (RRF_K + kw_rank[chunk_id])
            fused.append((chunk_id, rrf))

        fused.sort(key=lambda item: (-item[1], item[0]))
        output: list[RankedChunk] = []
        for rank_idx, (chunk_id, score) in enumerate(fused[:top_k], start=1):
            chunk = self.indexes.chunks_by_id[chunk_id]
            output.append(
                RankedChunk(
                    chunk=chunk,
                    score=score,
                    keyword_score=kw_score.get(chunk_id, 0.0),
                    vector_score=sem_score.get(chunk_id, 0.0),
                    rank=rank_idx,
                )
            )
        return output


async def build_indexes(
    chunks: list[ClauseChunk],
    runtime: RetrievalRuntime,
    *,
    document: Document | None = None,
    chunk_tags: dict[str, ChunkTag] | None = None,
    mode: SearchMode = "hybrid",
) -> RetrievalService:
    """Build BM25 and embedding indexes for one document."""
    if not chunks:
        raise ValueError("chunks must not be empty")

    embed_inputs: list[str] = []
    segment_groups: list[list[int]] = []

    for chunk in chunks:
        segments = segment_text_for_embedding(f"{chunk.heading}\n{chunk.text}")
        group: list[int] = []
        for segment in segments:
            group.append(len(embed_inputs))
            embed_inputs.append(segment)
        segment_groups.append(group)

    semantic_enabled = True
    vectors: list[np.ndarray] = []
    try:
        raw = await runtime.embed_texts(embed_inputs)
        if len(raw) != len(embed_inputs):
            raise ValueError("embedding count mismatch")
        matrix = _l2_normalize(np.asarray(raw, dtype=np.float64))
        for group in segment_groups:
            seg_vecs = matrix[group]
            vectors.append(_mean_pool(seg_vecs))
        embedding_matrix = np.vstack(vectors) if vectors else np.zeros((0, 0))
    except Exception:
        semantic_enabled = False
        dim = 0
        if vectors:
            dim = vectors[0].shape[0]
        elif embed_inputs:
            dim = 1
        embedding_matrix = np.zeros((len(chunks), dim))

    margin_keys = margin_keys_for_document(document) if document else None
    indexes = ChunkIndexes(
        chunks,
        chunk_tags=chunk_tags,
        embeddings=embedding_matrix,
        semantic_enabled=semantic_enabled,
        margin_keys=margin_keys if margin_keys else None,
    )
    return RetrievalService(
        indexes=indexes,
        runtime=runtime,
        mode=mode,
        semantic_degraded=not semantic_enabled,
    )