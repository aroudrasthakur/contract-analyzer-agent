"""Per-analysis runtime dependency container."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from contract_analysis.core.config import Settings
from contract_analysis.core.models import ExecutionBudget
from contract_analysis.observability.tracer import AnalysisTracer
from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import (
    PLANNING_TASK_ID,
    VERIFICATION_TASK_ID,
    BudgetManager,
)
from contract_analysis.runtime.checkpoints import BudgetLedgerStore, CheckpointFactory, ResumeGuard
from contract_analysis.runtime.embedding_gateway import EmbeddingGateway
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.llm_gateway import LLMGateway
from contract_analysis.runtime.progress import ProgressTracker
from contract_analysis.runtime.retrieval_gateway import RetrievalBackend, RetrievalGateway
from contract_analysis.runtime.termination import TerminationReason
from contract_analysis.tools.calculator import Calculator

__all__ = ["Runtime", "PLANNING_TASK_ID", "VERIFICATION_TASK_ID"]


class Runtime:
    """
    Per-analysis runtime context shared by concurrent specialist tasks.

    Implements ``contract_analysis.retrieval.runtime_protocol.RetrievalRuntime``.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        analysis_id: str,
        document_id: str,
        thread_id: str | None = None,
        execution_budget: ExecutionBudget | None = None,
        tracer: AnalysisTracer | None = None,
    ) -> None:
        self.settings = settings
        settings.ensure_runtime_dirs()
        self.analysis_id = analysis_id
        self.document_id = document_id
        self.thread_id = thread_id or analysis_id

        budget_snapshot = execution_budget or ExecutionBudget()
        self._active_time = ActiveTimeTracker(
            settings.execution_limits,
            accumulated_seconds=budget_snapshot.active_processing_seconds,
        )
        self.budget = BudgetManager(
            settings.execution_limits,
            snapshot=budget_snapshot,
            active_time=self._active_time,
        )
        self.logger = JsonlEventLogger(
            settings.contract_analysis_log_path,
            analysis_id=analysis_id,
            thread_id=self.thread_id,
        )
        self.tracer = tracer or AnalysisTracer.disabled()
        self.tracer.set_event_sink(self._trace_event_sink)
        self.budget.set_guardrail_listener(self._on_guardrail)
        self.progress = ProgressTracker()
        self.calculator = Calculator()
        self.checkpoints = CheckpointFactory(settings)
        self._resume_guard = ResumeGuard(
            settings.contract_analysis_db_path.parent / f"{self.thread_id}.resume.lock"
        )
        self._ledger_store = BudgetLedgerStore(
            settings.contract_analysis_db_path.parent / f"{self.thread_id}.ledger.sqlite"
        )

        self.llm = LLMGateway(
            settings,
            budget=self.budget,
            active_time=self._active_time,
            logger=self.logger,
        )
        self.embeddings = EmbeddingGateway(
            settings,
            budget=self.budget,
            active_time=self._active_time,
            logger=self.logger,
        )
        self.retrieval = RetrievalGateway(
            document_id=document_id,
            budget=self.budget,
            logger=self.logger,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        analysis_id: str,
        document_id: str,
        execution_budget: ExecutionBudget | None = None,
        thread_id: str | None = None,
        tracer: AnalysisTracer | None = None,
    ) -> Runtime:
        return cls(
            settings,
            analysis_id=analysis_id,
            document_id=document_id,
            thread_id=thread_id,
            execution_budget=execution_budget,
            tracer=tracer,
        )

    def _trace_event_sink(
        self, event_type: str, name: str, metadata: dict[str, Any], severity: str
    ) -> None:
        """Mirror trace decision/guardrail events into the local JSONL log."""
        task_id = metadata.get("task_id")
        review_id = metadata.get("review_id")
        finding_id = metadata.get("finding_id")
        self.logger.emit(
            event_type,
            component="observability",
            task_id=task_id if isinstance(task_id, str) else None,
            review_id=review_id if isinstance(review_id, str) else None,
            finding_id=finding_id if isinstance(finding_id, str) else None,
            status="blocked" if event_type == "guardrail_blocked" else None,
            severity=severity,
            metadata={"event": name, **metadata},
        )

    def _on_guardrail(self, guardrail: str, details: dict[str, Any]) -> None:
        self.tracer.guardrail_event(guardrail, details)

    def attach_retrieval_backend(self, backend: RetrievalBackend) -> None:
        self.retrieval.attach_backend(backend)

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_id: str | None = None,
    ) -> list[list[float]]:
        return await self.embeddings.embed_texts(texts, task_id=task_id)

    def reserve_retrieval_call(self, task_id: str) -> None:
        self.budget.reserve_retrieval_call(task_id)

    def snapshot_budget(self) -> ExecutionBudget:
        ledger = self.budget.in_flight_llm_ledger()
        if ledger:
            self._ledger_store.save(ledger)
        return self.budget.snapshot()

    def restore_budget(self, budget: ExecutionBudget) -> None:
        ledgers = self._ledger_store.load()
        self.budget.restore(budget)
        if ledgers:
            self.budget.restore_in_flight_conservatively(ledgers)
            self._ledger_store.clear()

    def pause_for_human_review(self) -> ExecutionBudget:
        self._active_time.pause()
        self.logger.emit("human_review_requested", component="runtime")
        return self.snapshot_budget()

    def pause_active_time(self) -> None:
        """Stop counting active time while an interactive reviewer is deciding."""
        self._active_time.pause()

    def resume_after_human_review(self, budget: ExecutionBudget) -> None:
        self.restore_budget(budget)
        self._active_time.resume()
        self.logger.emit("human_review_resumed", component="runtime")

    def record_progress_signatures(self, signatures: list[str]) -> bool:
        if not signatures:
            # Empty signature batches (e.g. verification with no findings) are not
            # meaningful progress rounds and must not consume the no-progress budget.
            return True
        if self.progress.end_iteration(new_signatures=signatures):
            self.budget.record_progress()
            return True
        hit = self.budget.record_no_progress_round()
        if hit:
            self.logger.emit("no_progress_detected", component="runtime", status="terminated")
        return False

    def mark_human_judgment_required(self) -> None:
        self.budget.set_termination_reason(TerminationReason.HUMAN_JUDGMENT_REQUIRED)

    def mark_critical_failure(self, *, category: str) -> None:
        self.budget.set_termination_reason(TerminationReason.CRITICAL_FAILURE)
        self.logger.emit(
            "budget_exhausted",
            component="runtime",
            status="critical_failure",
            error_category=category,
        )

    def resume_guard(self) -> ResumeGuard:
        return self._resume_guard

    @property
    def ledger_path(self) -> Path:
        return self._ledger_store.db_path