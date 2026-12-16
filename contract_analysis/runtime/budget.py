"""Atomic execution budget manager."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Any, AsyncIterator, Callable

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.core.models import ExecutionBudget

from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.errors import (
    ActiveTimeExhaustedError,
    AnalysisTerminatedError,
    BudgetExhaustedError,
)
from contract_analysis.runtime.termination import TerminationReason

# Stable task identifiers for non-specialist retrieval accounting.
PLANNING_TASK_ID = "planning"
VERIFICATION_TASK_ID = "verification"

# Called as listener(guardrail_name, details) whenever a guardrail blocks an
# operation or sets a termination reason. Observability only; never controls budgets.
GuardrailListener = Callable[[str, dict[str, Any]], None]


@dataclass(frozen=True, slots=True)
class LLMReservationLedger:
    """In-flight LLM reservation record for crash-safe ledger."""

    reservation_id: str
    reserved_input_tokens: int
    reserved_output_tokens: int
    charged_llm_call: bool


class BudgetManager:
    """
    Central execution budget with asyncio-safe LLM reservations.

    Limits are immutable at runtime; LLM agents cannot reset counters.
    """

    def __init__(
        self,
        limits: ExecutionLimits,
        *,
        snapshot: ExecutionBudget | None = None,
        active_time: ActiveTimeTracker,
    ) -> None:
        self.limits = limits
        self._active_time = active_time
        self._lock = RLock()
        self._llm_semaphore = asyncio.Semaphore(limits.max_concurrent_llm_requests)
        self._state = snapshot.model_copy(deep=True) if snapshot else ExecutionBudget()
        self.embedding_requests = 0
        self._in_flight_llm: dict[str, LLMReservationLedger] = {}
        self._guardrail_listener: GuardrailListener | None = None

    def set_guardrail_listener(self, listener: GuardrailListener | None) -> None:
        self._guardrail_listener = listener

    def _notify_guardrail(self, guardrail: str, **details: Any) -> None:
        listener = self._guardrail_listener
        if listener is None:
            return
        details.setdefault("termination_reason", self._state.termination_reason)
        try:
            listener(guardrail, details)
        except Exception:  # noqa: BLE001 - notification must never alter enforcement
            return

    def in_flight_llm_count(self) -> int:
        with self._lock:
            return len(self._in_flight_llm)

    def _assert_not_terminated_for(self, operation: str, task_id: str | None = None) -> None:
        if self.is_terminated():
            self._notify_guardrail(
                "analysis_terminated", operation=operation, task_id=task_id
            )
            raise AnalysisTerminatedError(self.termination_reason() or "terminated")

    def snapshot(self) -> ExecutionBudget:
        with self._lock:
            data = self._state.model_dump()
            data["active_processing_seconds"] = self._active_time.flush()
            return ExecutionBudget.model_validate(data)

    def restore(self, budget: ExecutionBudget) -> None:
        with self._lock:
            self._state = budget.model_copy(deep=True)
            self._active_time.restore(budget)

    def termination_reason(self) -> str | None:
        with self._lock:
            return self._state.termination_reason

    def set_termination_reason(self, reason: str) -> None:
        with self._lock:
            if self._state.termination_reason is None:
                self._state.termination_reason = reason

    def is_terminated(self) -> bool:
        with self._lock:
            return self._state.termination_reason is not None

    def assert_not_terminated(self) -> None:
        if self.is_terminated():
            raise AnalysisTerminatedError(self.termination_reason() or "terminated")

    def allow_finalization_without_llm(self) -> bool:
        """True when investigation should stop but report assembly may continue."""
        reason = self.termination_reason()
        if reason is None:
            return False
        return reason != TerminationReason.CRITICAL_FAILURE

    def _total_tokens_used_locked(self) -> int:
        return (
            self._state.input_tokens
            + self._state.output_tokens
            + self._state.reserved_tokens
        )

    def _enforce_limits(self) -> bool:
        return not self.limits.unlimited_execution

    def _check_active_time_locked(self) -> None:
        if not self._enforce_limits():
            return
        if self._active_time.is_exhausted():
            self._state.termination_reason = (
                self._state.termination_reason or TerminationReason.ACTIVE_TIME_EXHAUSTED
            )
            self._notify_guardrail(
                "active_time",
                limit_seconds=self.limits.max_active_processing_seconds,
            )
            raise ActiveTimeExhaustedError("active processing time exhausted")

    def reserve_retrieval_call(self, task_id: str) -> None:
        self._assert_not_terminated_for("retrieval", task_id)
        with self._lock:
            self._check_active_time_locked()
            task_count = self._state.retrieval_calls_by_task.get(task_id, 0)
            if (
                self._enforce_limits()
                and task_count >= self.limits.max_retrieval_calls_per_task
            ):
                self._notify_guardrail(
                    "retrieval_per_task_limit",
                    task_id=task_id,
                    used=task_count,
                    limit=self.limits.max_retrieval_calls_per_task,
                )
                raise BudgetExhaustedError("per-task retrieval limit exhausted")
            if (
                self._enforce_limits()
                and self._state.total_retrieval_calls >= self.limits.max_total_retrieval_calls
            ):
                self._state.termination_reason = (
                    self._state.termination_reason
                    or TerminationReason.RETRIEVAL_BUDGET_EXHAUSTED
                )
                self._notify_guardrail(
                    "retrieval_total_limit",
                    task_id=task_id,
                    used=self._state.total_retrieval_calls,
                    limit=self.limits.max_total_retrieval_calls,
                )
                raise BudgetExhaustedError("global retrieval limit exhausted")
            self._state.retrieval_calls_by_task[task_id] = task_count + 1
            self._state.total_retrieval_calls += 1

    def consume_planning_round(self) -> None:
        with self._lock:
            self._check_active_time_locked()
            if (
                self._enforce_limits()
                and self._state.planning_rounds >= self.limits.initial_planning_rounds
            ):
                self._state.termination_reason = (
                    self._state.termination_reason
                    or TerminationReason.PLANNING_LIMIT_EXHAUSTED
                )
                self._notify_guardrail(
                    "planning_round_limit",
                    used=self._state.planning_rounds,
                    limit=self.limits.initial_planning_rounds,
                )
                raise BudgetExhaustedError("planning round limit exhausted")
            self._state.planning_rounds += 1

    def consume_replanning_round(self) -> None:
        with self._lock:
            self._check_active_time_locked()
            if (
                self._enforce_limits()
                and self._state.replanning_rounds >= self.limits.max_replanning_rounds
            ):
                self._state.termination_reason = (
                    self._state.termination_reason
                    or TerminationReason.REPLANNING_LIMIT_EXHAUSTED
                )
                self._notify_guardrail(
                    "replanning_round_limit",
                    used=self._state.replanning_rounds,
                    limit=self.limits.max_replanning_rounds,
                )
                raise BudgetExhaustedError("replanning round limit exhausted")
            self._state.replanning_rounds += 1

    def consume_verification_round(self) -> None:
        with self._lock:
            self._check_active_time_locked()
            if (
                self._enforce_limits()
                and self._state.verification_rounds >= self.limits.max_verification_rounds
            ):
                self._state.termination_reason = (
                    self._state.termination_reason
                    or TerminationReason.VERIFICATION_LIMIT_EXHAUSTED
                )
                self._notify_guardrail(
                    "verification_round_limit",
                    used=self._state.verification_rounds,
                    limit=self.limits.max_verification_rounds,
                )
                raise BudgetExhaustedError("verification round limit exhausted")
            self._state.verification_rounds += 1

    def record_no_progress_round(self) -> bool:
        """Increment consecutive no-progress counter; return True if threshold hit."""
        with self._lock:
            if not self._enforce_limits():
                return False
            self._state.consecutive_no_progress_rounds += 1
            if (
                self._state.consecutive_no_progress_rounds
                >= self.limits.max_consecutive_no_progress_rounds
            ):
                self._state.termination_reason = (
                    self._state.termination_reason
                    or TerminationReason.NO_PROGRESS_THRESHOLD
                )
                self._notify_guardrail(
                    "no_progress",
                    consecutive_rounds=self._state.consecutive_no_progress_rounds,
                    limit=self.limits.max_consecutive_no_progress_rounds,
                )
                return True
            return False

    def record_progress(self) -> None:
        with self._lock:
            self._state.consecutive_no_progress_rounds = 0

    @asynccontextmanager
    async def reserve_llm_call(
        self,
        *,
        reservation_id: str,
        estimated_input_tokens: int,
        max_output_tokens: int,
    ) -> AsyncIterator[None]:
        """Atomically reserve one LLM call, tokens, and a concurrency slot."""
        self._assert_not_terminated_for("llm")
        await self._llm_semaphore.acquire()
        reserved = False
        ledger: LLMReservationLedger | None = None
        try:
            with self._lock:
                self._check_active_time_locked()
                if self._enforce_limits() and self._state.llm_calls >= self.limits.max_llm_calls:
                    self._state.termination_reason = (
                        self._state.termination_reason
                        or TerminationReason.LLM_BUDGET_EXHAUSTED
                    )
                    self._notify_guardrail(
                        "llm_call_limit",
                        used=self._state.llm_calls,
                        limit=self.limits.max_llm_calls,
                    )
                    raise BudgetExhaustedError("LLM call limit exhausted")
                reserve_total = estimated_input_tokens + max_output_tokens
                if (
                    self._enforce_limits()
                    and self._total_tokens_used_locked() + reserve_total
                    > self.limits.max_total_tokens
                ):
                    self._state.termination_reason = (
                        self._state.termination_reason
                        or TerminationReason.TOKEN_BUDGET_EXHAUSTED
                    )
                    self._notify_guardrail(
                        "token_budget",
                        operation="llm",
                        used=self._total_tokens_used_locked(),
                        requested=reserve_total,
                        limit=self.limits.max_total_tokens,
                    )
                    raise BudgetExhaustedError("token budget exhausted")
                self._state.llm_calls += 1
                self._state.reserved_tokens += reserve_total
                reserved = True
                ledger = LLMReservationLedger(
                    reservation_id=reservation_id,
                    reserved_input_tokens=estimated_input_tokens,
                    reserved_output_tokens=max_output_tokens,
                    charged_llm_call=True,
                )
                self._in_flight_llm[reservation_id] = ledger
            yield
        except Exception:
            if reserved and ledger is not None:
                self._reconcile_llm_locked(
                    ledger,
                    actual_input_tokens=ledger.reserved_input_tokens,
                    actual_output_tokens=ledger.reserved_output_tokens,
                )
                self._in_flight_llm.pop(reservation_id, None)
            raise
        finally:
            self._llm_semaphore.release()

    def reconcile_llm_call(
        self,
        reservation_id: str,
        *,
        actual_input_tokens: int | None,
        actual_output_tokens: int | None,
    ) -> None:
        with self._lock:
            ledger = self._in_flight_llm.pop(reservation_id, None)
            if ledger is None:
                return
            input_tokens = (
                ledger.reserved_input_tokens
                if actual_input_tokens is None
                else max(0, actual_input_tokens)
            )
            output_tokens = (
                ledger.reserved_output_tokens
                if actual_output_tokens is None
                else max(0, actual_output_tokens)
            )
            self._reconcile_llm_locked(
                ledger,
                actual_input_tokens=input_tokens,
                actual_output_tokens=output_tokens,
            )

    def _reconcile_llm_locked(
        self,
        ledger: LLMReservationLedger,
        *,
        actual_input_tokens: int,
        actual_output_tokens: int,
    ) -> None:
        reserved_total = (
            ledger.reserved_input_tokens + ledger.reserved_output_tokens
        )
        actual_total = actual_input_tokens + actual_output_tokens
        self._state.reserved_tokens = max(
            0, self._state.reserved_tokens - reserved_total
        )
        self._state.input_tokens += actual_input_tokens
        self._state.output_tokens += actual_output_tokens
        if actual_total < reserved_total:
            pass
        elif actual_total > reserved_total:
            extra = actual_total - reserved_total
            if (
                self._enforce_limits()
                and self._total_tokens_used_locked() + extra > self.limits.max_total_tokens
            ):
                self._state.termination_reason = (
                    self._state.termination_reason
                    or TerminationReason.TOKEN_BUDGET_EXHAUSTED
                )
                self._notify_guardrail(
                    "token_budget",
                    operation="llm_reconcile",
                    used=self._total_tokens_used_locked(),
                    limit=self.limits.max_total_tokens,
                )

    def reserve_embedding_tokens(self, estimated_tokens: int) -> None:
        with self._lock:
            self._check_active_time_locked()
            if (
                self._enforce_limits()
                and self._total_tokens_used_locked() + estimated_tokens
                > self.limits.max_total_tokens
            ):
                self._state.termination_reason = (
                    self._state.termination_reason
                    or TerminationReason.TOKEN_BUDGET_EXHAUSTED
                )
                self._notify_guardrail(
                    "token_budget",
                    operation="embedding",
                    used=self._total_tokens_used_locked(),
                    requested=estimated_tokens,
                    limit=self.limits.max_total_tokens,
                )
                raise BudgetExhaustedError("token budget exhausted for embedding")
            self._state.reserved_tokens += estimated_tokens
            self.embedding_requests += 1

    def reconcile_embedding_tokens(
        self,
        *,
        reserved_tokens: int,
        actual_tokens: int | None,
    ) -> None:
        with self._lock:
            actual = reserved_tokens if actual_tokens is None else max(0, actual_tokens)
            self._state.reserved_tokens = max(0, self._state.reserved_tokens - reserved_tokens)
            self._state.input_tokens += actual
            if actual > reserved_tokens:
                extra = actual - reserved_tokens
                if (
                    self._enforce_limits()
                    and self._total_tokens_used_locked() + extra > self.limits.max_total_tokens
                ):
                    self._state.termination_reason = (
                        self._state.termination_reason
                        or TerminationReason.TOKEN_BUDGET_EXHAUSTED
                    )
                    self._notify_guardrail(
                        "token_budget",
                        operation="embedding_reconcile",
                        used=self._total_tokens_used_locked(),
                        limit=self.limits.max_total_tokens,
                    )

    def in_flight_llm_ledger(self) -> list[LLMReservationLedger]:
        with self._lock:
            return list(self._in_flight_llm.values())

    def restore_in_flight_conservatively(self, ledgers: list[LLMReservationLedger]) -> None:
        """Charge reserved tokens/calls after a crash during external I/O."""
        with self._lock:
            for ledger in ledgers:
                self._in_flight_llm[ledger.reservation_id] = ledger
                self._reconcile_llm_locked(
                    ledger,
                    actual_input_tokens=ledger.reserved_input_tokens,
                    actual_output_tokens=ledger.reserved_output_tokens,
                )
                self._in_flight_llm.pop(ledger.reservation_id, None)