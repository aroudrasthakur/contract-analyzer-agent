"""Instrumented retrieval guardrails and caching."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from contract_analysis.core.models import ClauseChunk, RankedChunk, SearchFilters
from contract_analysis.runtime.budget import BudgetManager
from contract_analysis.runtime.events import JsonlEventLogger

_WS_RE = re.compile(r"\s+")


def normalize_query_fingerprint(query: str) -> str:
    collapsed = _WS_RE.sub(" ", query.strip().lower())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


class RetrievalBackend(Protocol):
    async def search(
        self,
        query: str,
        *,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]: ...

    async def lookup_clause(
        self,
        section_id: str,
        *,
        task_id: str,
    ) -> list[ClauseChunk]: ...

    async def get_chunk(self, chunk_id: str, *, task_id: str) -> ClauseChunk: ...


@dataclass(frozen=True, slots=True)
class _CacheKey:
    document_id: str
    mode: str
    fingerprint: str
    top_k: int
    filters_hash: str

    @staticmethod
    def for_search(
        document_id: str,
        query: str,
        *,
        top_k: int,
        filters: SearchFilters | None,
    ) -> _CacheKey:
        filters_blob = (
            filters.model_dump(mode="json") if filters else {}
        )
        filters_hash = hashlib.sha256(
            json.dumps(filters_blob, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return _CacheKey(
            document_id=document_id,
            mode="search",
            fingerprint=normalize_query_fingerprint(query),
            top_k=top_k,
            filters_hash=filters_hash,
        )

    @staticmethod
    def for_lookup(document_id: str, section_id: str) -> _CacheKey:
        return _CacheKey(
            document_id=document_id,
            mode="lookup_clause",
            fingerprint=normalize_query_fingerprint(section_id),
            top_k=0,
            filters_hash="",
        )

    @staticmethod
    def for_chunk(document_id: str, chunk_id: str) -> _CacheKey:
        return _CacheKey(
            document_id=document_id,
            mode="get_chunk",
            fingerprint=hashlib.sha256(chunk_id.encode("utf-8")).hexdigest(),
            top_k=0,
            filters_hash="",
        )


class RetrievalGateway:
    """Wrap retrieval backends with limits, caching, and logging."""

    def __init__(
        self,
        *,
        document_id: str,
        budget: BudgetManager,
        logger: JsonlEventLogger,
        agent_role: str | None = None,
        iteration: int | None = None,
    ) -> None:
        self._document_id = document_id
        self._budget = budget
        self._logger = logger
        self._agent_role = agent_role
        self._iteration = iteration
        self._backend: RetrievalBackend | None = None
        self._cache: dict[_CacheKey, Any] = {}

    def attach_backend(self, backend: RetrievalBackend) -> None:
        self._backend = backend

    async def search(
        self,
        query: str,
        *,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]:
        key = _CacheKey.for_search(
            self._document_id, query, top_k=top_k, filters=filters
        )
        return await self._dispatch(
            key,
            task_id=task_id,
            metadata={"requested_top_k": top_k},
            runner=lambda backend: backend.search(
                query, top_k=top_k, filters=filters, task_id=task_id
            ),
        )

    async def lookup_clause(self, section_id: str, *, task_id: str) -> list[ClauseChunk]:
        key = _CacheKey.for_lookup(self._document_id, section_id)
        return await self._dispatch(
            key,
            task_id=task_id,
            metadata={"section_id": section_id},
            runner=lambda backend: backend.lookup_clause(section_id, task_id=task_id),
        )

    async def get_chunk(self, chunk_id: str, *, task_id: str) -> ClauseChunk:
        key = _CacheKey.for_chunk(self._document_id, chunk_id)
        return await self._dispatch(
            key,
            task_id=task_id,
            metadata={"chunk_id": chunk_id},
            runner=lambda backend: backend.get_chunk(chunk_id, task_id=task_id),
        )

    async def _dispatch(
        self,
        key: _CacheKey,
        *,
        task_id: str,
        metadata: dict,
        runner: Any,
    ) -> Any:
        if self._backend is None:
            raise RuntimeError("retrieval backend not attached")

        self._budget.reserve_retrieval_call(task_id)
        started = time.perf_counter()
        self._logger.emit(
            "retrieval_requested",
            component="retrieval_gateway",
            agent_role=self._agent_role,
            task_id=task_id,
            iteration=self._iteration,
            metadata={
                "mode": key.mode,
                "query_fingerprint": key.fingerprint,
                **metadata,
            },
        )
        try:
            if key in self._cache:
                result = self._cache[key]
                duration_ms = (time.perf_counter() - started) * 1000
                self._logger.emit(
                    "retrieval_cache_hit",
                    component="retrieval_gateway",
                    agent_role=self._agent_role,
                    task_id=task_id,
                    iteration=self._iteration,
                    duration_ms=duration_ms,
                    status="cache_hit",
                    metadata={
                        "mode": key.mode,
                        "query_fingerprint": key.fingerprint,
                        "chunk_ids": _chunk_ids_from_result(result),
                    },
                )
                return result

            result = await runner(self._backend)
            self._cache[key] = result
            duration_ms = (time.perf_counter() - started) * 1000
            self._logger.emit(
                "retrieval_completed",
                component="retrieval_gateway",
                agent_role=self._agent_role,
                task_id=task_id,
                iteration=self._iteration,
                duration_ms=duration_ms,
                status="success",
                metadata={
                    "mode": key.mode,
                    "query_fingerprint": key.fingerprint,
                    "chunk_ids": _chunk_ids_from_result(result),
                },
            )
            return result
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            self._logger.emit(
                "retrieval_completed",
                component="retrieval_gateway",
                agent_role=self._agent_role,
                task_id=task_id,
                iteration=self._iteration,
                duration_ms=duration_ms,
                status="failed",
                error_category=exc.__class__.__name__,
                metadata={"mode": key.mode, "query_fingerprint": key.fingerprint},
            )
            raise


def _chunk_ids_from_result(result: Any) -> list[str]:
    if isinstance(result, ClauseChunk):
        return [result.chunk_id]
    if isinstance(result, list):
        ids: list[str] = []
        for item in result:
            if isinstance(item, RankedChunk):
                ids.append(item.chunk.chunk_id)
            elif isinstance(item, ClauseChunk):
                ids.append(item.chunk_id)
        return ids
    return []