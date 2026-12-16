"""Global timeout behavior."""

from __future__ import annotations

import asyncio

import pytest

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.errors import ActiveTimeExhaustedError


@pytest.mark.asyncio
async def test_operation_timeout_when_active_time_exhausted() -> None:
    limits = ExecutionLimits(
        unlimited_execution=False,
        max_active_processing_seconds=0.01,
    )
    tracker = ActiveTimeTracker(limits)
    await asyncio.sleep(0.02)
    assert tracker.is_exhausted()
    assert tracker.operation_timeout_seconds(cap=30.0) == 0.0

    async def _noop() -> None:
        if tracker.operation_timeout_seconds() <= 0:
            raise ActiveTimeExhaustedError("deadline")

    with pytest.raises(ActiveTimeExhaustedError):
        await _noop()