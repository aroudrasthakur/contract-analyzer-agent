"""Checkpoint and resume guard tests."""

from __future__ import annotations

import warnings

import pytest

from contract_analysis.core.state import build_checkpoint_serializer, initial_state
from contract_analysis.runtime.budget import LLMReservationLedger
from contract_analysis.runtime.checkpoints import (
    BudgetLedgerStore,
    CheckpointFactory,
    CheckpointSession,
    ResumeGuard,
    clear_analysis_thread,
)


@pytest.mark.asyncio
async def test_clear_analysis_thread_removes_checkpoint(settings, tmp_path) -> None:
    from contract_analysis.core.state import initial_execution_budget
    from contract_analysis.graph.builder import compile_analysis_graph
    from contract_analysis.runtime.adapter import RuntimeAdapter
    from contract_analysis.runtime.context import Runtime

    thread_id = "stale_analysis"
    async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
        runtime = Runtime.from_settings(
            settings,
            analysis_id=thread_id,
            document_id="pending",
            execution_budget=initial_execution_budget(),
        )
        adapter = RuntimeAdapter(runtime)
        compiled = compile_analysis_graph(checkpointer=checkpointer)
        config = {
            "configurable": {
                "thread_id": thread_id,
                "runtime_adapter": adapter,
                "pdf_path": str(tmp_path / "does-not-exist.pdf"),
                "interactive": False,
            },
            "recursion_limit": settings.execution_limits.langgraph_recursion_limit,
        }
        await compiled.ainvoke(
            {"analysis_id": thread_id, "execution_budget": initial_execution_budget()},
            config,
        )
        snapshot_config = {"configurable": {"thread_id": thread_id}}
        assert await checkpointer.aget_tuple(snapshot_config) is not None
        await clear_analysis_thread(checkpointer, thread_id, settings)
        assert await checkpointer.aget_tuple(snapshot_config) is None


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


def test_checkpoint_serializer_allowlist_covers_document(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    assert serializer._allowed_msgpack_modules is not True
    allowed = serializer._allowed_msgpack_modules
    assert allowed is not None
    assert ("contract_analysis.core.models", "Document") in allowed
    payload = serializer.dumps_typed(initial_state(sample_document))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        serializer.loads_typed(payload)