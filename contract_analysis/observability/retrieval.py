"""Retrieval span helpers (semantic, BM25, hybrid, clause, cross-reference, chunk)."""

from __future__ import annotations

import contextlib
import json
from typing import Any, Iterator

from contract_analysis.core.models import ClauseChunk, RankedChunk, SearchFilters
from contract_analysis.observability.privacy import fingerprint
from contract_analysis.observability.tracer import Span, child_span, current_span

SEMANTIC_SEARCH = "semantic_search"
KEYWORD_SEARCH = "keyword_search"  # BM25
HYBRID_SEARCH = "hybrid_search"
CLAUSE_LOOKUP = "clause_lookup"
CROSS_REFERENCE_LOOKUP = "cross_reference_lookup"
CHUNK_LOOKUP = "chunk_lookup"

_SPAN_NAMES = {
    SEMANTIC_SEARCH: "Retrieval: Semantic Search",
    KEYWORD_SEARCH: "Retrieval: BM25 Search",
    HYBRID_SEARCH: "Retrieval: Hybrid Search",
    CLAUSE_LOOKUP: "Retrieval: Clause Lookup",
    CROSS_REFERENCE_LOOKUP: "Retrieval: Cross-Reference Lookup",
    CHUNK_LOOKUP: "Retrieval: Chunk Lookup",
}
_EXCERPT_CHARS = 500
_TASK_AGENT_FALLBACK = {"planning": "PLANNING", "verification": "VERIFICATION"}


def calling_agent(task_id: str | None) -> str | None:
    span = current_span()
    role = span.metadata.get("agent_role") if span is not None else None
    if role:
        return str(role)
    return _TASK_AGENT_FALLBACK.get(task_id or "")


def _filters_summary(filters: SearchFilters | None) -> dict[str, Any] | None:
    if filters is None:
        return None
    return {
        "section_ids": list(filters.section_ids),
        "page_numbers": list(filters.page_numbers),
        "rule_ids": list(filters.rule_ids),
        "agent_roles": [r.value for r in filters.agent_roles],
    }


class RetrievalTrace:
    """Handle used by the caller to record the retrieval result."""

    def __init__(self, span: Span, *, method: str, request_key: str) -> None:
        self.span = span
        self.method = method
        self.request_key = request_key
        self.result_chunk_ids: list[str] = []
        self.repeated_request = False

    def record_result(self, result: Any, *, remaining_budget: dict[str, Any] | None = None) -> None:
        try:
            self._record(result, remaining_budget)
        except Exception:  # noqa: BLE001
            self.span.tracer.stats.record_internal_error()

    def _record(self, result: Any, remaining_budget: dict[str, Any] | None) -> None:
        chunks: list[ClauseChunk] = []
        scores: list[dict[str, Any]] = []
        if isinstance(result, ClauseChunk):
            chunks = [result]
        elif isinstance(result, list):
            for item in result:
                if isinstance(item, RankedChunk):
                    chunks.append(item.chunk)
                    scores.append(
                        {
                            "chunk_id": item.chunk.chunk_id,
                            "rank": item.rank,
                            "score": round(item.score, 6),
                            "keyword_score": round(item.keyword_score, 6),
                            "vector_score": round(item.vector_score, 6),
                        }
                    )
                elif isinstance(item, ClauseChunk):
                    chunks.append(item)
        chunk_ids = [c.chunk_id for c in chunks]
        self.result_chunk_ids = chunk_ids
        cache_hit = self.span.metadata.get("cache_hit")
        observation = self.span.tracer.stats.record_retrieval(
            method=self.method,
            request_key=self.request_key,
            chunk_ids=chunk_ids,
            cache_hit=cache_hit if isinstance(cache_hit, bool) else None,
        )
        self.repeated_request = observation.repeated_request
        outputs: dict[str, Any] = {
            "outcome": "success",
            "returned_count": len(chunk_ids),
            "chunk_ids": chunk_ids,
            "scores": scores,
            "repeated_request": observation.repeated_request,
            "new_evidence_chunk_count": len(observation.new_chunk_ids),
            "new_evidence_chunk_ids": observation.new_chunk_ids,
        }
        if remaining_budget is not None:
            outputs["remaining_retrieval_budget"] = remaining_budget
        if self.span.tracer.content_mode:
            outputs["documents"] = [
                {
                    "page_content": c.text[:_EXCERPT_CHARS],
                    "metadata": {"chunk_id": c.chunk_id, "section_id": c.section_id},
                }
                for c in chunks
            ]
        self.span.add_metadata(
            {
                "returned_count": len(chunk_ids),
                "repeated_request": observation.repeated_request,
            }
        )
        self.span.set_outputs(outputs)


@contextlib.contextmanager
def retrieval_span(
    *,
    method: str,
    task_id: str,
    top_k: int | None = None,
    query: str | None = None,
    identifier: str | None = None,
    filters: SearchFilters | None = None,
    cache_hit: bool | None = None,
) -> Iterator[RetrievalTrace]:
    """Trace one retrieval call; the span becomes current (embedding calls nest under it)."""
    lookup_value = query if query is not None else (identifier or "")
    query_fp = fingerprint(lookup_value)
    filters_view = _filters_summary(filters)
    request_key = json.dumps(
        [method, query_fp, top_k, filters_view], sort_keys=True, default=str
    )
    metadata: dict[str, Any] = {
        "retrieval_method": method,
        "task_id": task_id,
        "calling_agent": calling_agent(task_id),
        "top_k": top_k,
        "query_fingerprint": query_fp,
        "cache_hit": cache_hit,
    }
    inputs: dict[str, Any] = {"query_fingerprint": query_fp, "top_k": top_k}
    if identifier is not None:
        inputs["identifier"] = identifier
    if filters_view is not None:
        inputs["filters"] = filters_view
    if query is not None:
        inputs["query"] = query  # removed by the sanitizer in metadata-only mode
    with child_span(
        _SPAN_NAMES.get(method, "Retrieval"),
        run_type="retriever",
        inputs=inputs,
        metadata=metadata,
        tags=["retrieval", method],
    ) as span:
        yield RetrievalTrace(span, method=method, request_key=request_key)
