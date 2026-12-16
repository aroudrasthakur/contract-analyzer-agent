"""Embedding gateway token accounting."""

from __future__ import annotations

import pytest

from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import BudgetManager
from contract_analysis.runtime.embedding_gateway import EmbeddingGateway
from contract_analysis.runtime.events import JsonlEventLogger


class _FakeEmbeddings:
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]


@pytest.mark.asyncio
async def test_embedding_counts_tokens(settings) -> None:
    active = ActiveTimeTracker(settings.execution_limits)
    budget = BudgetManager(settings.execution_limits, active_time=active)
    logger = JsonlEventLogger(
        settings.contract_analysis_log_path,
        analysis_id="analysis-embed",
        thread_id="analysis-embed",
    )
    gateway = EmbeddingGateway(
        settings,
        budget=budget,
        active_time=active,
        logger=logger,
    )
    gateway._client = _FakeEmbeddings()  # type: ignore[assignment]
    await gateway.embed_texts(["alpha", "beta longer text"])
    snap = budget.snapshot()
    assert snap.input_tokens > 0
    assert budget.embedding_requests == 1