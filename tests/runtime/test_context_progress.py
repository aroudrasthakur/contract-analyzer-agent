"""Runtime progress accounting from context."""

from __future__ import annotations

from contract_analysis.core.config import ExecutionLimits, Settings
from contract_analysis.core.state import initial_execution_budget
from contract_analysis.runtime.context import Runtime


def test_empty_progress_signatures_do_not_trigger_no_progress(tmp_path) -> None:
    limits = ExecutionLimits(
        unlimited_execution=False,
        max_consecutive_no_progress_rounds=1,
    )
    settings = Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
        },
        limits=limits,
    )
    runtime = Runtime.from_settings(
        settings,
        analysis_id="progress_test",
        document_id="doc",
        execution_budget=initial_execution_budget(),
    )
    assert runtime.record_progress_signatures([]) is True
    assert runtime.budget.termination_reason() is None