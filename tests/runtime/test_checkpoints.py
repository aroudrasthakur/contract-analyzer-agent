"""Checkpoint and resume guard tests."""

from __future__ import annotations

import asyncio
import warnings

import pytest

from contract_analysis.core.state import (
    build_checkpoint_serializer,
    initial_review_state,
)
from contract_analysis.graph.execution import start_review
from contract_analysis.graph.execution import get_review_state, read_review_snapshot
from contract_analysis.runtime.checkpoints import (
    REVIEW_CHECKPOINT_NAMESPACE,
    CheckpointFactory,
    ResumeGuard,
    checkpoint_id_timestamp,
    clear_analysis_thread,
    load_latest_review_states,
    review_checkpoint_path,
)
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    complete_review_payload,
    write_contract_pdf,
)


@pytest.mark.asyncio
async def test_clear_analysis_thread_removes_checkpoint(settings, tmp_path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="stale_analysis",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
    )
    factory = CheckpointFactory(settings)
    async with factory.review_session() as checkpointer:
        snapshot_config = {"configurable": {"thread_id": "stale_analysis"}}
        assert await checkpointer.aget_tuple(snapshot_config) is not None
        await clear_analysis_thread(checkpointer, "stale_analysis", settings)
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


def test_checkpoint_serializer_allowlist_covers_document(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    assert serializer._allowed_msgpack_modules is not True
    allowed = serializer._allowed_msgpack_modules
    assert allowed is not None
    assert ("contract_analysis.core.models", "Document") in allowed
    payload = serializer.dumps_typed(initial_review_state(sample_document))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        serializer.loads_typed(payload)


def test_checkpoint_id_timestamp_reads_uuid_v6() -> None:
    stamp = checkpoint_id_timestamp("1f1fcc25-e23a-6bdd-8017-c025c73b56ed")
    assert stamp == "2026-12-20T22:11:55.844707+00:00"
    assert checkpoint_id_timestamp("not-a-checkpoint") is None
    assert checkpoint_id_timestamp("550e8400-e29b-41d4-a716-446655440000") is None


def test_review_checkpoint_path_uses_v2_sqlite(settings) -> None:
    v2 = review_checkpoint_path(settings.contract_analysis_db_path)
    assert v2 != settings.contract_analysis_db_path
    assert v2.name.endswith(".v2.sqlite")
    assert REVIEW_CHECKPOINT_NAMESPACE == "architecture_v2"


@pytest.mark.asyncio
async def test_review_checkpointer_opens_v2_file(settings) -> None:
    factory = CheckpointFactory(settings)
    async with factory.review_session() as saver:
        assert saver is not None
    assert factory.review_db_path.exists()
    assert factory.review_db_path.name.endswith(".v2.sqlite")


def test_checkpoint_serializer_round_trips_review_state(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    state = initial_review_state(sample_document, analysis_id="review-checkpoint")
    payload = serializer.dumps_typed(state)
    restored = serializer.loads_typed(payload)
    assert restored["analysis_id"] == "review-checkpoint"
    assert restored["architecture_version"] == "2"


@pytest.mark.asyncio
async def test_latest_checkpoint_query_loads_history_without_graph(settings, tmp_path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="history_query",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
    )
    latest = load_latest_review_states(settings)
    assert "history_query" in latest
    stored = await get_review_state("history_query", settings=settings)
    assert stored is not None
    assert latest["history_query"]["analysis_id"] == "history_query"
    assert latest["history_query"]["run_status"] == stored["run_status"]
    snapshot, interrupted, error = await read_review_snapshot("history_query", settings=settings)
    assert error is None
    assert interrupted is False
    assert snapshot is not None
    assert snapshot["analysis_id"] == "history_query"


@pytest.mark.asyncio
async def test_snapshot_reads_during_review_do_not_raise_operational_errors(settings, tmp_path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    task = asyncio.create_task(
        start_review(
            pdf_path=pdf_path,
            settings=settings,
            analysis_id="concurrent_snapshot",
            interactive=False,
            review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
        )
    )
    errors: list[str] = []
    while not task.done():
        _snapshot, _interrupted, error = await read_review_snapshot(
            "concurrent_snapshot", settings=settings
        )
        if error:
            errors.append(error)
        await asyncio.sleep(0)
    await task
    assert errors == []
    snapshot, interrupted, error = await read_review_snapshot(
        "concurrent_snapshot", settings=settings
    )
    assert error is None
    assert interrupted is False
    assert snapshot is not None
