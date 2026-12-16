"""Budget manager concurrency and reservation tests."""

from __future__ import annotations

import asyncio
import uuid

import pytest

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.core.models import ExecutionBudget
from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import BudgetManager
from contract_analysis.runtime.errors import BudgetExhaustedError
from contract_analysis.runtime.termination import TerminationReason


def _manager(limits: ExecutionLimits | None = None) -> BudgetManager:
    limits = limits or ExecutionLimits(
        unlimited_execution=False,
        max_llm_calls=20,
        max_total_tokens=10_000,
        max_concurrent_llm_requests=2,
        max_total_retrieval_calls=5,
        max_retrieval_calls_per_task=2,
    )
    active = ActiveTimeTracker(limits)
    return BudgetManager(limits, active_time=active)


@pytest.mark.asyncio
async def test_concurrent_llm_reservations_respect_semaphore() -> None:
    mgr = _manager()
    concurrent = 0
    peak = 0
    lock = asyncio.Lock()

    async def one_call() -> None:
        nonlocal concurrent, peak
        async with mgr.reserve_llm_call(
            reservation_id=uuid.uuid4().hex,
            estimated_input_tokens=10,
            max_output_tokens=10,
        ):
            async with lock:
                concurrent += 1
                peak = max(peak, concurrent)
            await asyncio.sleep(0.05)
            async with lock:
                concurrent -= 1

    await asyncio.gather(*(one_call() for _ in range(6)))
    assert peak <= 2
    snapshot = mgr.snapshot()
    assert snapshot.llm_calls == 6


@pytest.mark.asyncio
async def test_token_reconciliation_releases_unused_reserve() -> None:
    mgr = _manager()
    reservation_id = uuid.uuid4().hex
    async with mgr.reserve_llm_call(
        reservation_id=reservation_id,
        estimated_input_tokens=100,
        max_output_tokens=100,
    ):
        pass
    mgr.reconcile_llm_call(
        reservation_id,
        actual_input_tokens=20,
        actual_output_tokens=10,
    )
    snap = mgr.snapshot()
    assert snap.input_tokens == 20
    assert snap.output_tokens == 10
    assert snap.reserved_tokens == 0


@pytest.mark.asyncio
async def test_failed_request_still_counts_llm_call() -> None:
    mgr = _manager(
        ExecutionLimits(
            unlimited_execution=False,
            max_llm_calls=2,
            max_concurrent_llm_requests=1,
        )
    )
    reservation_id = uuid.uuid4().hex
    with pytest.raises(RuntimeError):
        async with mgr.reserve_llm_call(
            reservation_id=reservation_id,
            estimated_input_tokens=10,
            max_output_tokens=10,
        ):
            raise RuntimeError("boom")
    assert mgr.snapshot().llm_calls == 1


def test_retrieval_limits_per_task_and_global() -> None:
    mgr = _manager()
    mgr.reserve_retrieval_call("task_a")
    mgr.reserve_retrieval_call("task_a")
    with pytest.raises(BudgetExhaustedError):
        mgr.reserve_retrieval_call("task_a")
    mgr.reserve_retrieval_call("task_b")
    mgr.reserve_retrieval_call("task_b")
    mgr.reserve_retrieval_call("task_c")
    with pytest.raises(BudgetExhaustedError):
        mgr.reserve_retrieval_call("task_d")
    assert mgr.termination_reason() == TerminationReason.RETRIEVAL_BUDGET_EXHAUSTED


def test_snapshot_and_restore_round_trip() -> None:
    mgr = _manager()
    mgr.reserve_retrieval_call("t1")
    snap = mgr.snapshot()
    limited = ExecutionLimits(unlimited_execution=False)
    other = BudgetManager(
        limited,
        snapshot=ExecutionBudget(),
        active_time=ActiveTimeTracker(limited),
    )
    other.restore(snap)
    restored = other.snapshot()
    assert restored.total_retrieval_calls == snap.total_retrieval_calls
    assert restored.retrieval_calls_by_task == snap.retrieval_calls_by_task


def test_no_progress_threshold_sets_termination() -> None:
    limits = ExecutionLimits(
        unlimited_execution=False,
        max_consecutive_no_progress_rounds=1,
    )
    mgr = BudgetManager(
        limits,
        active_time=ActiveTimeTracker(limits),
    )
    assert mgr.record_no_progress_round() is True
    assert mgr.termination_reason() == TerminationReason.NO_PROGRESS_THRESHOLD