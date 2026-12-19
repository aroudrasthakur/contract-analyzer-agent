"""In-process counters collected alongside trace spans (thread-safe)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


@dataclass
class TraceStats:
    """
    Operational counters for one tracer (one process-level analysis execution).

    These supplement, and never replace, the deterministic ``ExecutionMetrics``
    accounting persisted in SQLite checkpoints.
    """

    llm_requests: int = 0
    llm_retries: int = 0
    llm_failures: int = 0
    structured_output_failures: int = 0
    provider_input_tokens: int = 0
    provider_output_tokens: int = 0
    llm_calls_without_provider_usage: int = 0
    max_concurrent_llm_requests: int = 0
    estimated_cost_usd: float = 0.0
    cost_unknown_calls: int = 0
    guardrail_events: Counter = field(default_factory=Counter)
    tool_rejections: int = 0
    export_errors: int = 0
    internal_errors: int = 0
    _lock: Lock = field(default_factory=Lock)

    def record_llm(
        self,
        *,
        retry: bool,
        failed: bool,
        structured_failure: bool,
        input_tokens: int | None,
        output_tokens: int | None,
        cost_usd: float | None,
        concurrent: int,
    ) -> None:
        with self._lock:
            self.llm_requests += 1
            if retry:
                self.llm_retries += 1
            if failed:
                self.llm_failures += 1
            if structured_failure:
                self.structured_output_failures += 1
            if input_tokens is None and output_tokens is None:
                self.llm_calls_without_provider_usage += 1
            else:
                self.provider_input_tokens += input_tokens or 0
                self.provider_output_tokens += output_tokens or 0
            # A completed call without a price (unknown model or missing usage)
            # makes the run total unknowable; failed calls are not billed.
            self._add_cost_locked(cost_usd, count_unknown=not failed)
            self.max_concurrent_llm_requests = max(self.max_concurrent_llm_requests, concurrent)

    def _add_cost_locked(self, cost_usd: float | None, *, count_unknown: bool) -> None:
        if cost_usd is None:
            if count_unknown:
                self.cost_unknown_calls += 1
            return
        self.estimated_cost_usd += cost_usd

    def record_guardrail(self, guardrail: str) -> None:
        with self._lock:
            self.guardrail_events[guardrail] += 1

    def record_tool_rejection(self) -> None:
        with self._lock:
            self.tool_rejections += 1

    def record_export_error(self) -> int:
        with self._lock:
            self.export_errors += 1
            return self.export_errors

    def record_internal_error(self) -> None:
        with self._lock:
            self.internal_errors += 1

    def estimated_cost(self) -> float | None:
        """Total estimated cost, or ``None`` if any priced call had an unknown model."""
        with self._lock:
            if self.cost_unknown_calls or self.llm_requests == 0:
                return None
            return round(self.estimated_cost_usd, 6)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "llm_requests": self.llm_requests,
                "llm_retries": self.llm_retries,
                "llm_failures": self.llm_failures,
                "structured_output_failures": self.structured_output_failures,
                "provider_input_tokens": self.provider_input_tokens,
                "provider_output_tokens": self.provider_output_tokens,
                "llm_calls_without_provider_usage": self.llm_calls_without_provider_usage,
                "max_concurrent_llm_requests": self.max_concurrent_llm_requests,
                "guardrail_events": dict(self.guardrail_events),
                "tool_rejections": self.tool_rejections,
                "export_errors": self.export_errors,
                "internal_errors": self.internal_errors,
            }
