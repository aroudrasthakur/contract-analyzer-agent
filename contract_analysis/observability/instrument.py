"""Reusable instrumentation helpers for the single-reviewer LangGraph path.

Graph nodes (Workstream F) call these helpers at node boundaries. This module
does not wire the graph. Repeated ``review_agent`` invocations share one span
name and are distinguished by ``iteration`` metadata.
"""

from __future__ import annotations

import contextlib
import time
from datetime import datetime, timezone
from typing import Any, Iterator, Mapping

from contract_analysis.core.models import ARCHITECTURE_VERSION, ExecutionMetrics
from contract_analysis.observability.correlation import (
    CorrelationRecord,
    correlation_from_context,
    git_commit_id,
    merge_correlation,
    policy_version_from_policies,
)
from contract_analysis.observability.errors import categorize_error, is_graph_interrupt
from contract_analysis.observability.snapshot import (
    ExecutionMetricsSnapshot,
    MetricsCollector,
    persist_snapshot,
    snapshot_from_context,
)
from contract_analysis.observability.tracer import (
    CONTINUATION_RUN_NAME,
    ROOT_RUN_NAME,
    AnalysisTracer,
    Span,
    current_span,
    disable_langchain_autotracing,
)
from contract_analysis.validation.metrics import (
    CitationValidationMetrics,
    ReviewCoverageMetrics,
)

# Consistent span names for the revised architecture.
SPAN_DOCUMENT_INGESTION = "Document Ingestion"
SPAN_RULEBOOK_LOADING = "Rulebook Loading"
SPAN_COMPANY_POLICY_LOADING = "Company-Policy Loading"
SPAN_REVIEW_AGENT = "Review Agent"
SPAN_MODEL_CALL = "Model Call"
SPAN_TOOL_EXECUTION = "Tool Execution"
SPAN_CALCULATOR = "Calculator"
SPAN_PAGE_LOOKUP = "Page Lookup"
SPAN_EXACT_TEXT_LOOKUP = "Exact Text Lookup"
SPAN_STRUCTURED_OUTPUT = "Structured Output Validation"
SPAN_CITATION_VALIDATION = "Citation Validation"
SPAN_RULE_COVERAGE = "Rule Coverage Validation"
SPAN_FINDING_REASSESSMENT = "Finding Reassessment"
SPAN_HUMAN_REVIEW_PREPARATION = "Human Review Preparation"
SPAN_HUMAN_REVIEW_INTERRUPT = "Human Review Interrupt"
SPAN_HUMAN_DECISION_RECORDING = "Human Decision Recording"
SPAN_GRAPH_RESUMPTION = "Graph Resumption"
SPAN_RISK_AGGREGATION = "Risk Aggregation"
SPAN_REPORT_GENERATION = "Report Generation"

NODE_SPAN_NAMES: dict[str, str] = {
    "parse_document": SPAN_DOCUMENT_INGESTION,
    "initialize_review": "Initialize Review",
    "lookup_validated_cache": "Validated Analysis Cache Lookup",
    "load_validated_cache": "Validated Analysis Cache Load",
    "review_agent": SPAN_REVIEW_AGENT,
    "execute_tools": SPAN_TOOL_EXECUTION,
    "validate_review": "Validate Review",
    "prepare_human_review": SPAN_HUMAN_REVIEW_PREPARATION,
    "human_review_interrupt": SPAN_HUMAN_REVIEW_INTERRUPT,
    "record_human_decisions": SPAN_HUMAN_DECISION_RECORDING,
    "generate_report": SPAN_REPORT_GENERATION,
}

TOOL_SPAN_NAMES: dict[str, str] = {
    "calculate": SPAN_CALCULATOR,
    "calculator": SPAN_CALCULATOR,
    "lookup_page": SPAN_PAGE_LOOKUP,
    "page_lookup": SPAN_PAGE_LOOKUP,
    "find_exact_text": SPAN_EXACT_TEXT_LOOKUP,
    "exact_text_lookup": SPAN_EXACT_TEXT_LOOKUP,
}


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class ReviewInstrumentation:
    """Per-analysis observability facade for the revised graph."""

    def __init__(
        self,
        tracer: AnalysisTracer,
        *,
        logger: Any | None = None,
        collector: MetricsCollector | None = None,
        correlation: CorrelationRecord | None = None,
    ) -> None:
        self.tracer = tracer
        self.logger = logger
        self.collector = collector or MetricsCollector()
        self.correlation = correlation
        self._wall_started = time.perf_counter()
        self._active_started: float | None = time.perf_counter()
        if logger is not None and correlation is not None:
            logger.set_correlation(correlation.as_json())
        if logger is not None and getattr(tracer, "_event_sink", None) is None:
            tracer.set_event_sink(self._logger_sink)

    def _logger_sink(
        self, event_type: str, name: str, metadata: dict[str, Any], severity: str
    ) -> None:
        if self.logger is None:
            return
        self.logger.emit(
            event_type,
            component="observability",
            status="blocked" if event_type == "guardrail_blocked" else None,
            severity=severity,
            operation=metadata.get("operation") if isinstance(metadata, dict) else None,
            metadata={"event": name, **metadata},
        )

    @classmethod
    def from_context(
        cls,
        tracer: AnalysisTracer,
        context: Mapping[str, Any] | None,
        *,
        logger: Any | None = None,
    ) -> ReviewInstrumentation:
        return cls(
            tracer,
            logger=logger,
            collector=MetricsCollector.from_context(context),
            correlation=correlation_from_context(context),
        )

    def bind_correlation(self, correlation: CorrelationRecord) -> None:
        self.correlation = correlation
        if self.logger is not None:
            self.logger.set_correlation(correlation.as_json())

    def start_correlation(
        self,
        *,
        analysis_id: str,
        thread_id: str,
        document_hash: str | None = None,
        model: str | None = None,
        rulebook_version: str | None = None,
        policy_version: str | None = None,
        policies: Any = None,
        recursion_limit: int | None = None,
        execution_status: str = "in_progress",
        previous: Mapping[str, Any] | None = None,
    ) -> CorrelationRecord:
        prior = correlation_from_context(previous) if previous else self.correlation
        record = CorrelationRecord(
            analysis_id=analysis_id,
            thread_id=thread_id,
            document_hash=document_hash or (prior.document_hash if prior else None),
            architecture_version=ARCHITECTURE_VERSION,
            git_commit=git_commit_id() or (prior.git_commit if prior else None),
            model=model or (prior.model if prior else None),
            rulebook_version=rulebook_version or (prior.rulebook_version if prior else None),
            policy_version=policy_version
            or policy_version_from_policies(policies)
            or (prior.policy_version if prior else None),
            execution_status=execution_status,
            tracing_status=self.tracer.status,
            trace_content_mode=self.tracer.settings.content_mode,
            root_trace_id=prior.root_trace_id if prior else None,
            root_run_id=prior.root_run_id if prior else None,
            trace_ids=list(prior.trace_ids) if prior else [],
            human_review_requested_at=prior.human_review_requested_at if prior else None,
        )
        if recursion_limit is not None:
            self.collector.set_recursion_limit(recursion_limit)
        self.collector.set_tracing(status=self.tracer.status)
        self.bind_correlation(record)
        return record

    def persist_context(self, previous: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """JSON-safe observability_context for ReviewState checkpoints."""
        ctx = dict(previous or {})
        if self.correlation is not None:
            root = self.tracer.root
            update = self.correlation.model_copy()
            if root is not None:
                update.root_trace_id = update.root_trace_id or root.trace_id
                update.root_run_id = update.root_run_id or root.span_id
                update.latest_trace_id = root.trace_id
                update.latest_run_id = root.span_id
                ids = list(update.trace_ids)
                if root.trace_id not in ids:
                    ids.append(root.trace_id)
                update.trace_ids = ids
                update.exported_to_langsmith = update.exported_to_langsmith or root.exported
                if root.exported:
                    update.langsmith_project = self.tracer.settings.project
            ctx = merge_correlation(ctx, update)
            ctx = self.tracer.correlation_context(
                analysis_id=update.analysis_id,
                thread_id=update.thread_id,
                previous=ctx,
            )
        snapshot = self.collector.snapshot
        return persist_snapshot(ctx, snapshot)

    def restore_metrics(self, context: Mapping[str, Any] | None) -> ExecutionMetricsSnapshot:
        snapshot = snapshot_from_context(context)
        self.collector.restore(snapshot)
        return snapshot

    def core_metrics(self) -> ExecutionMetrics:
        return self.collector.snapshot.to_execution_metrics()

    def _emit(
        self,
        event_type: str,
        *,
        operation: str,
        status: str | None = None,
        duration_ms: float | None = None,
        error_category: str | None = None,
        iteration: int | None = None,
        metadata: dict[str, Any] | None = None,
        finding_id: str | None = None,
        review_id: str | None = None,
    ) -> None:
        if self.logger is None:
            return
        payload = dict(metadata or {})
        payload["metric_updates"] = {
            "llm_requests": self.collector.snapshot.llm_requests,
            "tool_calls": self.collector.snapshot.tool_calls,
            "review_agent_iterations": self.collector.snapshot.review_agent_iterations,
            "validation_passes": self.collector.snapshot.validation_passes,
        }
        self.logger.emit(
            event_type,
            component="observability",
            iteration=iteration if iteration is not None else (
                self.correlation.agent_iteration if self.correlation else None
            ),
            duration_ms=duration_ms,
            status=status,
            error_category=error_category,
            finding_id=finding_id,
            review_id=review_id,
            operation=operation,
            metadata=payload,
        )

    def _touch_operation(self, operation: str, *, iteration: int | None = None) -> dict[str, Any]:
        metadata: dict[str, Any] = {"operation": operation, "architecture_version": ARCHITECTURE_VERSION}
        if self.correlation is not None:
            self.correlation.current_operation = operation
            if iteration is not None:
                self.correlation.agent_iteration = iteration
            metadata.update(self.correlation.as_metadata())
        if iteration is not None:
            metadata["iteration"] = iteration
            metadata["agent_iteration"] = iteration
        return metadata

    @contextlib.contextmanager
    def analysis_execution(
        self,
        *,
        continuation: bool = False,
        previous_context: Mapping[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
    ) -> Iterator[Span]:
        """Open a root trace for this process execution. Resume uses a linked continuation root."""
        name = CONTINUATION_RUN_NAME if continuation else ROOT_RUN_NAME
        metadata = self._touch_operation("analysis", iteration=None)
        if continuation and previous_context:
            metadata["continuation_of_trace_id"] = previous_context.get("root_trace_id")
            metadata["continuation_of_run_id"] = previous_context.get("root_run_id")
            metadata["previous_trace_id"] = previous_context.get("latest_trace_id")
            metadata["run_kind"] = "continuation"
        else:
            metadata["run_kind"] = "analysis"
        self._wall_started = time.perf_counter()
        self._active_started = time.perf_counter()
        with self.tracer.analysis_root(name=name, metadata=metadata, inputs=inputs or {}):
            root = self.tracer.root
            if root is not None and self.correlation is not None:
                if continuation:
                    self.correlation.continuation_of_trace_id = metadata.get("continuation_of_trace_id")
                    self.correlation.continuation_of_run_id = metadata.get("continuation_of_run_id")
                self.correlation.latest_trace_id = root.trace_id
                self.correlation.latest_run_id = root.span_id
                if not continuation:
                    self.correlation.root_trace_id = root.trace_id
                    self.correlation.root_run_id = root.span_id
            if continuation:
                with self.node(SPAN_GRAPH_RESUMPTION, operation="graph_resumption"):
                    pass
            try:
                yield root if root is not None else self.tracer.root_span()
            except BaseException as exc:
                if is_graph_interrupt(exc):
                    self.conclude_for_human_review()
                else:
                    self.collector.record_graph_error(categorize_error(exc))
                    if self.tracer.root is None or not self.tracer.root.ended:
                        self.tracer.finish(status="error", error=categorize_error(exc), final=False)
                raise
            else:
                if self.tracer.root is None or not self.tracer.root.ended:
                    self.tracer.finish(status="incomplete", final=False)

    def conclude_for_human_review(self) -> dict[str, Any]:
        """Close the active execution trace. Do not keep a span open while waiting."""
        requested_at = utcnow().isoformat()
        if self.correlation is not None:
            self.correlation.human_review_requested_at = requested_at
            self.correlation.execution_status = "awaiting_human"
            self.correlation.current_operation = "human_review_interrupt"
        self.collector.record_wall_clock(time.perf_counter() - self._wall_started)
        self._wall_started = time.perf_counter()
        self._active_started = None
        self._emit(
            "human_review_requested",
            operation="human_review_interrupt",
            status="interrupted",
        )
        if self.tracer.root is None or not self.tracer.root.ended:
            self.tracer.finish(status="interrupted_for_human_review", final=False)
        ctx = self.persist_context()
        ctx["human_review_requested_at"] = requested_at
        return ctx

    def record_cache_event(self, event: str, metadata: dict[str, Any] | None = None) -> None:
        payload = {"cache_event": event, **(metadata or {})}
        try:
            self._emit("cache_event", operation="validated_analysis_cache", status="success", metadata=payload)
        except Exception:
            return

    def record_routing_decision(self, decision: Any) -> None:
        payload = {
            "action": getattr(getattr(decision, "action", None), "value", getattr(decision, "action", None)),
            "reason_codes": list(getattr(decision, "reason_codes", []) or []),
            "targeted_criterion_count": len(getattr(decision, "targeted_criterion_ids", []) or []),
            "targeted_finding_count": len(getattr(decision, "targeted_finding_ids", []) or []),
        }
        try:
            self._emit("routing_decision", operation="validate_review", status="success", metadata=payload)
        except Exception:
            return

    def record_human_wait_from_context(self, context: Mapping[str, Any] | None) -> float | None:
        requested = None
        if context:
            requested = context.get("human_review_requested_at")
            nested = context.get("correlation") if isinstance(context.get("correlation"), dict) else {}
            requested = requested or nested.get("human_review_requested_at")
        if not requested:
            return None
        try:
            started = datetime.fromisoformat(str(requested))
        except ValueError:
            return None
        waited = max(0.0, (utcnow() - started).total_seconds())
        self.collector.record_human_wait(waited)
        return waited

    @contextlib.contextmanager
    def node(
        self,
        name: str | None = None,
        *,
        operation: str,
        iteration: int | None = None,
        metadata: dict[str, Any] | None = None,
        record_node_metric: bool = True,
    ) -> Iterator[Span]:
        span_name = name or NODE_SPAN_NAMES.get(operation, operation)
        meta = self._touch_operation(operation, iteration=iteration)
        if metadata:
            meta.update(metadata)
        tags = [operation]
        if iteration is not None:
            tags.append(f"iteration:{iteration}")
        started = time.perf_counter()
        self._emit("node_started", operation=operation, status="started", iteration=iteration)
        try:
            with disable_langchain_autotracing():
                with self.tracer.span(span_name, metadata=meta, tags=tags) as span:
                    yield span
        except BaseException as exc:
            duration = time.perf_counter() - started
            if is_graph_interrupt(exc):
                self._emit(
                    "node_completed",
                    operation=operation,
                    status="interrupted",
                    duration_ms=duration * 1000,
                    iteration=iteration,
                )
            else:
                category = categorize_error(exc)
                self.collector.record_graph_error(category)
                self._emit(
                    "node_failed",
                    operation=operation,
                    status="failed",
                    duration_ms=duration * 1000,
                    error_category=category,
                    iteration=iteration,
                )
            raise
        else:
            duration = time.perf_counter() - started
            if record_node_metric:
                self.collector.record_node(operation, duration)
            self._emit(
                "node_completed",
                operation=operation,
                status="success",
                duration_ms=duration * 1000,
                iteration=iteration,
            )

    @contextlib.contextmanager
    def review_agent(self, iteration: int) -> Iterator[Span]:
        """One review-agent invocation. Same span name every time; iteration distinguishes them."""
        self.collector.record_review_iteration()
        with self.node(
            SPAN_REVIEW_AGENT,
            operation="review_agent",
            iteration=iteration,
            metadata={"agent": "review", "logical_agent": "review_agent"},
        ) as span:
            yield span

    @contextlib.contextmanager
    def model_call(
        self,
        *,
        purpose: str,
        model: str,
        iteration: int | None = None,
        attempt: int = 1,
        request_kind: str = "initial",
        inputs: dict[str, Any] | None = None,
    ) -> Iterator[Span]:
        meta = self._touch_operation("model_call", iteration=iteration)
        meta.update(
            {
                "request_purpose": purpose,
                "model": model,
                "ls_model_name": model,
                "ls_provider": "openai",
                "attempt": attempt,
                "retry_count": max(0, attempt - 1),
                "request_kind": request_kind,
            }
        )
        parent = current_span()
        tracer = parent.tracer if parent is not None else self.tracer
        with tracer.span(
            SPAN_MODEL_CALL,
            parent=parent,
            run_type="llm",
            metadata=meta,
            tags=["llm", purpose, request_kind],
            inputs=inputs,
        ) as span:
            yield span

    @contextlib.contextmanager
    def tool_execution(
        self,
        *,
        tool_name: str,
        tool_call_id: str,
        iteration: int | None = None,
        parent_model_call_id: str | None = None,
        rule_id: str | None = None,
        finding_id: str | None = None,
    ) -> Iterator[Span]:
        span_name = TOOL_SPAN_NAMES.get(tool_name, SPAN_TOOL_EXECUTION)
        meta = self._touch_operation("tool_execution", iteration=iteration)
        meta.update(
            {
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "parent_model_call_id": parent_model_call_id,
                "rule_id": rule_id,
                "finding_id": finding_id,
            }
        )
        started = time.perf_counter()
        try:
            with self.tracer.span(span_name, metadata=meta, tags=["tool", tool_name], run_type="tool") as span:
                yield span
        except BaseException as exc:
            duration = time.perf_counter() - started
            category = categorize_error(exc)
            self.collector.record_tool(name=tool_name, duration_seconds=duration)
            self._emit(
                "tool_failed",
                operation="tool_execution",
                status="failed",
                duration_ms=duration * 1000,
                error_category=category,
                iteration=iteration,
                finding_id=finding_id,
                metadata={"tool_name": tool_name, "tool_call_id": tool_call_id},
            )
            raise
        else:
            duration = time.perf_counter() - started
            self.collector.record_tool(name=tool_name, duration_seconds=duration)
            self._emit(
                "tool_completed",
                operation="tool_execution",
                status="success",
                duration_ms=duration * 1000,
                iteration=iteration,
                finding_id=finding_id,
                metadata={"tool_name": tool_name, "tool_call_id": tool_call_id},
            )

    def record_tool_result(
        self,
        span: Span,
        *,
        status: str,
        error_category: str | None = None,
        duration_ms: float | None = None,
    ) -> None:
        span.add_metadata(
            {
                "result_status": status,
                "error_category": error_category,
                "duration_ms": duration_ms,
            }
        )
        span.set_outputs({"outcome": status, "error_category": error_category})

    @contextlib.contextmanager
    def structured_output_validation(self, *, iteration: int | None = None) -> Iterator[Span]:
        started = time.perf_counter()
        with self.node(
            SPAN_STRUCTURED_OUTPUT,
            operation="structured_output_validation",
            iteration=iteration,
            record_node_metric=False,
        ) as span:
            yield span
        self.collector.record_validation(
            kind="structured_output", duration_seconds=time.perf_counter() - started
        )

    def record_structured_output_outcome(
        self, span: Span, *, outcome: str, error_category: str | None = None
    ) -> None:
        span.add_metadata(
            {
                "structured_output_parsing_outcome": outcome,
                "error_category": error_category,
            }
        )
        span.set_outputs({"outcome": outcome, "error_category": error_category})

    @contextlib.contextmanager
    def citation_validation(self) -> Iterator[Span]:
        started = time.perf_counter()
        with self.node(
            SPAN_CITATION_VALIDATION,
            operation="citation_validation",
            record_node_metric=False,
        ) as span:
            yield span
        self.collector.record_validation(kind="citation", duration_seconds=time.perf_counter() - started)

    def record_citation_validation(self, span: Span, metrics: CitationValidationMetrics) -> None:
        payload = metrics.as_trace_outputs()
        span.set_outputs(payload)
        span.add_metadata({"duration_ms": metrics.duration_ms, "measures": payload["measures"]})
        self.collector.record_citation_outcomes(
            checked=metrics.citations_checked,
            exact_matches=metrics.exact_matches,
            invalid_quotations=metrics.invalid_quotations,
            incorrect_pages=metrics.incorrect_source_pages,
            ambiguous_locations=metrics.ambiguous_quotation_locations,
            unavailable_source=metrics.unavailable_source_text,
        )
        self._emit(
            "citation_validation_completed",
            operation="citation_validation",
            status="success" if metrics.invalid_quotations == 0 else "issues_found",
            duration_ms=metrics.duration_ms,
            metadata={
                "citations_checked": metrics.citations_checked,
                "exact_matches": metrics.exact_matches,
                "invalid_quotations": metrics.invalid_quotations,
                "finding_ids": metrics.finding_ids,
            },
        )

    @contextlib.contextmanager
    def rule_coverage_validation(self) -> Iterator[Span]:
        started = time.perf_counter()
        with self.node(
            SPAN_RULE_COVERAGE,
            operation="rule_coverage_validation",
            record_node_metric=False,
        ) as span:
            yield span
        self.collector.record_validation(
            kind="rule_coverage", duration_seconds=time.perf_counter() - started
        )

    def record_rule_coverage(self, span: Span, metrics: ReviewCoverageMetrics) -> None:
        payload = metrics.as_trace_outputs()
        span.set_outputs(payload)
        self._emit(
            "coverage_validation_completed",
            operation="rule_coverage_validation",
            status="success" if metrics.missing_rule_outcomes == 0 else "issues_found",
            duration_ms=metrics.duration_ms,
            metadata={
                "total_rules": metrics.total_rules,
                "mandatory_rules": metrics.mandatory_rules,
                "applicable_rules": metrics.applicable_rules,
                "missing_rule_outcomes": metrics.missing_rule_outcomes,
            },
        )

    @contextlib.contextmanager
    def finding_reassessment(
        self,
        *,
        finding_id: str,
        revision: int,
        reason: str,
        iteration: int | None = None,
    ) -> Iterator[Span]:
        self.collector.snapshot  # keep collector live
        with self.node(
            SPAN_FINDING_REASSESSMENT,
            operation="finding_reassessment",
            iteration=iteration,
            metadata={
                "finding_id": finding_id,
                "finding_revision": revision,
                "reassessment_reason": reason,
            },
        ) as span:
            self.collector.record_reassessment()
            yield span

    def record_semantic_review(
        self,
        *,
        supported: int,
        partially_supported: int,
        unsupported: int,
        ambiguous: int,
    ) -> None:
        """Semantic interpretation counts, independent of citation matching."""
        self.collector.record_review_outcomes(
            supported=supported,
            partially_supported=partially_supported,
            unsupported=unsupported,
            ambiguous=ambiguous,
        )

    @contextlib.contextmanager
    def human_review_preparation(self) -> Iterator[Span]:
        with self.node(SPAN_HUMAN_REVIEW_PREPARATION, operation="prepare_human_review") as span:
            yield span

    @contextlib.contextmanager
    def human_review_interrupt(self) -> Iterator[Span]:
        with self.node(
            SPAN_HUMAN_REVIEW_INTERRUPT,
            operation="human_review_interrupt",
            record_node_metric=False,
        ) as span:
            yield span

    @contextlib.contextmanager
    def human_decision_recording(self) -> Iterator[Span]:
        with self.node(SPAN_HUMAN_DECISION_RECORDING, operation="record_human_decisions") as span:
            yield span

    @contextlib.contextmanager
    def risk_aggregation(self) -> Iterator[Span]:
        with self.node(SPAN_RISK_AGGREGATION, operation="risk_aggregation") as span:
            yield span

    @contextlib.contextmanager
    def report_generation(self) -> Iterator[Span]:
        with self.node(SPAN_REPORT_GENERATION, operation="generate_report") as span:
            yield span

    @contextlib.contextmanager
    def rulebook_loading(self) -> Iterator[Span]:
        with self.node(SPAN_RULEBOOK_LOADING, operation="rulebook_loading") as span:
            yield span

    @contextlib.contextmanager
    def company_policy_loading(self) -> Iterator[Span]:
        with self.node(SPAN_COMPANY_POLICY_LOADING, operation="company_policy_loading") as span:
            yield span

    @contextlib.contextmanager
    def document_ingestion(self) -> Iterator[Span]:
        with self.node(SPAN_DOCUMENT_INGESTION, operation="parse_document") as span:
            yield span

    def finish(self, *, status: str, error: str | None = None, final: bool = True) -> dict[str, Any]:
        if self.correlation is not None:
            self.correlation.execution_status = status
        self.collector.record_wall_clock(time.perf_counter() - self._wall_started)
        self._wall_started = time.perf_counter()
        snapshot = self.collector.snapshot
        if self.tracer.stats.snapshot().get("export_errors"):
            self.collector.set_tracing(
                status=self.tracer.status,
                failure="langsmith_export_failed",
            )
            snapshot = self.collector.snapshot
        metrics = snapshot.as_json()
        if self.tracer.root is None or not self.tracer.root.ended:
            self.tracer.finish(status=status, error=error, final=final)
        root = self.tracer.root
        if root is not None:
            root.add_metadata({"review_metrics": metrics, "execution_status": status})
        self._emit(
            "analysis_completed" if final else "trace_event",
            operation="analysis",
            status=status,
            error_category=error,
            metadata={"metrics": metrics},
        )
        return self.persist_context()
