"""Checkpoint and resume guard tests."""

from __future__ import annotations

import pytest

from contract_analysis.core.state import build_checkpoint_serializer, initial_state
from contract_analysis.runtime.budget import LLMReservationLedger
from contract_analysis.runtime.checkpoints import BudgetLedgerStore, CheckpointFactory, ResumeGuard


@pytest.mark.asyncio
async def test_sqlite_checkpointer_opens(settings) -> None:
    factory = CheckpointFactory(settings)
    async with factory.session() as saver:
        assert saver is not None


def test_resume_guard_blocks_simultaneous_resume(tmp_path) -> None:
    lock_path = tmp_path / "resume.lock"
    guard = ResumeGuard(lock_path)
    with guard.acquire("thread-a"):
        with pytest.raises(RuntimeError):
            with guard.acquire("thread-b"):
                pass


def test_budget_ledger_round_trip(tmp_path) -> None:
    store = BudgetLedgerStore(tmp_path / "ledger.sqlite")
    ledger = LLMReservationLedger(
        reservation_id="r1",
        reserved_input_tokens=50,
        reserved_output_tokens=25,
        charged_llm_call=True,
    )
    store.save([ledger])
    loaded = store.load()
    assert loaded[0].reservation_id == "r1"
    store.clear()
    assert store.load() == []


def test_checkpoint_serializer_round_trips_state(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    state = initial_state(sample_document)
    payload = serializer.dumps_typed(state)
    restored = serializer.loads_typed(payload)
    assert restored["analysis_id"] == state["analysis_id"]