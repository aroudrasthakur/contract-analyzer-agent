"""Runtime context integration tests."""

from __future__ import annotations

import time

from contract_analysis.core.models import ExecutionBudget
from contract_analysis.runtime import Runtime
from contract_analysis.runtime.budget import LLMReservationLedger
from contract_analysis.runtime.termination import TerminationReason


def test_pause_resume_preserves_budget(settings, doc_id: str) -> None:
    runtime = Runtime.from_settings(
        settings,
        analysis_id="analysis-1",
        document_id=doc_id,
        execution_budget=ExecutionBudget(total_retrieval_calls=2),
    )
    runtime.budget.reserve_retrieval_call("t1")
    before = runtime.pause_for_human_review()
    assert before.total_retrieval_calls == 3
    time.sleep(0.05)
    runtime.resume_after_human_review(before)
    snap = runtime.snapshot_budget()
    assert snap.total_retrieval_calls == 3


def test_partial_finalization_allowed_when_llm_budget_exhausted(settings, doc_id: str) -> None:
    runtime = Runtime.from_settings(
        settings,
        analysis_id="analysis-2",
        document_id=doc_id,
    )
    runtime.budget.set_termination_reason(TerminationReason.LLM_BUDGET_EXHAUSTED)
    assert runtime.budget.allow_finalization_without_llm() is True


def test_budget_restoration_applies_ledger(settings, doc_id: str) -> None:
    runtime = Runtime.from_settings(
        settings,
        analysis_id="analysis-3",
        document_id=doc_id,
    )
    runtime._ledger_store.save(
        [
            LLMReservationLedger(
                reservation_id="r1",
                reserved_input_tokens=30,
                reserved_output_tokens=10,
                charged_llm_call=True,
            )
        ]
    )
    runtime.restore_budget(ExecutionBudget())
    snap = runtime.snapshot_budget()
    assert snap.input_tokens == 30
    assert snap.output_tokens == 10