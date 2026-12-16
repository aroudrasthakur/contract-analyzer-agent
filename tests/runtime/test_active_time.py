"""Active processing time tests."""

from __future__ import annotations

import time

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.core.models import ExecutionBudget
from contract_analysis.runtime.active_time import ActiveTimeTracker


def test_human_wait_excluded_from_active_time() -> None:
    limits = ExecutionLimits(
        unlimited_execution=False,
        max_active_processing_seconds=10.0,
    )
    tracker = ActiveTimeTracker(limits)
    time.sleep(0.05)
    before_pause = tracker.flush()
    tracker.pause()
    time.sleep(0.08)
    tracker.resume()
    after_resume = tracker.flush()
    assert after_resume - before_pause < 0.06


def test_restore_from_budget() -> None:
    limits = ExecutionLimits(
        unlimited_execution=False,
        max_active_processing_seconds=5.0,
    )
    tracker = ActiveTimeTracker(limits, accumulated_seconds=2.5)
    tracker.restore(ExecutionBudget(active_processing_seconds=4.0))
    assert tracker.remaining_seconds() <= 1.01