"""Monotonic active processing time tracking."""

from __future__ import annotations

import time
from threading import RLock

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.core.models import ExecutionBudget


class ActiveTimeTracker:
    """
    Track active processing time with pause/resume for human review.

    Human waiting time is excluded from accumulation.
    """

    def __init__(
        self,
        limits: ExecutionLimits,
        *,
        accumulated_seconds: float = 0.0,
    ) -> None:
        self._limits = limits
        self._accumulated = float(accumulated_seconds)
        self._lock = RLock()
        self._segment_start: float | None = time.monotonic()
        self._paused = False

    def remaining_seconds(self) -> float:
        if self._limits.unlimited_execution:
            return self._limits.max_active_processing_seconds
        with self._lock:
            used = self._accumulated + self._segment_elapsed_locked()
            return max(0.0, self._limits.max_active_processing_seconds - used)

    def is_exhausted(self) -> bool:
        if self._limits.unlimited_execution:
            return False
        return self.remaining_seconds() <= 0.0

    def pause(self) -> None:
        with self._lock:
            if self._paused:
                return
            self._accumulated += self._segment_elapsed_locked()
            self._segment_start = None
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            if not self._paused:
                return
            self._segment_start = time.monotonic()
            self._paused = False

    def operation_timeout_seconds(self, *, cap: float = 30.0) -> float:
        if self._limits.unlimited_execution:
            return cap
        remaining = self.remaining_seconds()
        if remaining <= 0.0:
            return 0.0
        return min(cap, remaining)

    def flush(self) -> float:
        """Persist accumulated active seconds and return the total."""
        with self._lock:
            self._accumulated += self._segment_elapsed_locked()
            if not self._paused:
                self._segment_start = time.monotonic()
            return self._accumulated

    def restore(self, budget: ExecutionBudget) -> None:
        with self._lock:
            self._accumulated = float(budget.active_processing_seconds)
            if self._paused:
                self._segment_start = None
            else:
                self._segment_start = time.monotonic()

    def _segment_elapsed_locked(self) -> float:
        if self._segment_start is None:
            return 0.0
        return max(0.0, time.monotonic() - self._segment_start)