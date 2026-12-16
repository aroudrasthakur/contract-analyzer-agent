"""Retrieval gateway limits and caching."""

from __future__ import annotations

import pytest

from contract_analysis.core.models import ClauseChunk, RankedChunk, SourceSpan
from contract_analysis.runtime.errors import BudgetExhaustedError
from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import BudgetManager
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.retrieval_gateway import RetrievalGateway


class _FakeBackend:
    def __init__(self) -> None:
        self.search_calls = 0

    async def search(self, query: str, *, top_k: int, filters, task_id: str) -> list[RankedChunk]:
        self.search_calls += 1
        chunk = ClauseChunk(
            chunk_id="c1",
            document_id="ab" * 32,
            section_id="1",
            heading="Payment",
            text="Inline fixture clause.",
            page_numbers=[1],
            source_spans=[SourceSpan(page_number=1, start_offset=0, end_offset=10)],
            cross_references=[],
        )
        return [RankedChunk(chunk=chunk, score=1.0, rank=1)]

    async def lookup_clause(self, section_id: str, *, task_id: str) -> list[ClauseChunk]:
        return []

    async def get_chunk(self, chunk_id: str, *, task_id: str) -> ClauseChunk:
        raise KeyError(chunk_id)


async def _gateway(settings, doc_id: str) -> tuple[RetrievalGateway, _FakeBackend]:
    active = ActiveTimeTracker(settings.execution_limits)
    budget = BudgetManager(settings.execution_limits, active_time=active)
    logger = JsonlEventLogger(
        settings.contract_analysis_log_path,
        analysis_id="analysis-test",
        thread_id="analysis-test",
    )
    backend = _FakeBackend()
    gateway = RetrievalGateway(
        document_id=doc_id,
        budget=budget,
        logger=logger,
    )
    gateway.attach_backend(backend)
    return gateway, backend


async def test_duplicate_query_uses_cache_but_counts_retrieval(settings, doc_id: str) -> None:
    gateway, backend = await _gateway(settings, doc_id)
    await gateway.search("payment terms", top_k=3, filters=None, task_id="task1")
    await gateway.search("payment terms", top_k=3, filters=None, task_id="task1")
    assert backend.search_calls == 1
    assert gateway._budget.snapshot().total_retrieval_calls == 2


async def test_retrieval_global_limit(settings, doc_id: str) -> None:
    gateway, _ = await _gateway(settings, doc_id)
    await gateway.search("a", top_k=1, filters=None, task_id="t1")
    await gateway.search("b", top_k=1, filters=None, task_id="t2")
    await gateway.search("c", top_k=1, filters=None, task_id="t3")
    with pytest.raises(BudgetExhaustedError):
        await gateway.search("d", top_k=1, filters=None, task_id="t4")