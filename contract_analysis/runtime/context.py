"""Per-analysis runtime dependency container."""

from __future__ import annotations

from typing import Any

from contract_analysis.core.config import Settings
from contract_analysis.core.models import ExecutionMetrics
from contract_analysis.observability.instrument import ReviewInstrumentation
from contract_analysis.observability.tracer import AnalysisTracer
from contract_analysis.runtime.checkpoints import CheckpointFactory, ResumeGuard
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.llm_gateway import OpenAIReviewModel
from contract_analysis.runtime.summary_model import OpenAISummaryModel
from contract_analysis.tools.calculator import Calculator
from contract_analysis.tools.executor import ReviewToolExecutor

__all__ = ["ReviewRuntime"]


class ReviewRuntime:
    """
    Per-analysis runtime for the architecture-v2 review graph.

    Holds settings, logging, tracing, the review model, and tool execution.
    Application budget quotas are not enforced on this path. Counters live on
    ``ExecutionMetrics`` / ``ReviewInstrumentation``. LangGraph's recursion
    limit remains a framework setting and is recorded, not removed.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        analysis_id: str,
        document_id: str,
        thread_id: str | None = None,
        tracer: AnalysisTracer | None = None,
        review_model: Any | None = None,
        summary_model: Any | None = None,
        instrumentation: ReviewInstrumentation | None = None,
    ) -> None:
        self.settings = settings
        settings.ensure_runtime_dirs()
        self.analysis_id = analysis_id
        self.document_id = document_id
        self.thread_id = thread_id or analysis_id
        self.logger = JsonlEventLogger(
            settings.contract_analysis_log_path,
            analysis_id=analysis_id,
            thread_id=self.thread_id,
        )
        self.tracer = tracer or AnalysisTracer.disabled()
        self.tracer.set_event_sink(self._trace_event_sink)
        self.instrumentation = instrumentation or ReviewInstrumentation(
            self.tracer, logger=self.logger
        )
        self.review_model = review_model or OpenAIReviewModel(
            settings,
            logger=self.logger,
            instrumentation=self.instrumentation,
            collector=self.instrumentation.collector,
        )
        if summary_model is not None:
            self.summary_model = summary_model
        elif review_model is not None:
            self.summary_model = None
        else:
            self.summary_model = OpenAISummaryModel(
                settings,
                logger=self.logger,
                instrumentation=self.instrumentation,
                collector=self.instrumentation.collector,
            )
        self.tool_executor = ReviewToolExecutor(instrumentation=self.instrumentation)
        self.calculator = Calculator()
        self.checkpoints = CheckpointFactory(settings)
        self._resume_guard = ResumeGuard(
            self.checkpoints.review_db_path.parent / f"{self.thread_id}.v2.resume.lock"
        )
        self.recursion_limit = settings.execution_limits.langgraph_recursion_limit
        self.execution_metrics = ExecutionMetrics(recursion_limit=self.recursion_limit)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        analysis_id: str,
        document_id: str,
        thread_id: str | None = None,
        tracer: AnalysisTracer | None = None,
        review_model: Any | None = None,
        summary_model: Any | None = None,
        instrumentation: ReviewInstrumentation | None = None,
    ) -> ReviewRuntime:
        return cls(
            settings,
            analysis_id=analysis_id,
            document_id=document_id,
            thread_id=thread_id,
            tracer=tracer,
            review_model=review_model,
            summary_model=summary_model,
            instrumentation=instrumentation,
        )

    def _trace_event_sink(
        self, event_type: str, name: str, metadata: dict[str, Any], severity: str
    ) -> None:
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

    def resume_guard(self) -> ResumeGuard:
        return self._resume_guard
