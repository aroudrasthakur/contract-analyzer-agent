"""Checkpoint-compatible execution metrics for the single-reviewer architecture.

``core.ExecutionMetrics`` is frozen and stores a subset of counters. This
snapshot is the C-owned, JSON-safe record graph nodes persist inside
``ReviewState.observability_context``. Token totals stay ``null`` when any
successful model call lacked provider usage.
"""

from __future__ import annotations

from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator

from contract_analysis.core.models import ExecutionMetrics
from contract_analysis.observability.correlation import METRICS_SNAPSHOT_KEY

SNAPSHOT_SCHEMA_VERSION = "2"


class ExecutionMetricsSnapshot(BaseModel):
    """Serializable metrics for one analysis thread, including resume accumulation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SNAPSHOT_SCHEMA_VERSION
    llm_requests: int = 0
    llm_successes: int = 0
    llm_failures: int = 0
    llm_retries: int = 0
    review_agent_iterations: int = 0
    langgraph_node_executions: int = 0
    tool_calls: int = 0
    calculator_calls: int = 0
    page_lookups: int = 0
    source_text_lookups: int = 0
    validation_passes: int = 0
    citation_validation_passes: int = 0
    rule_coverage_validation_passes: int = 0
    structured_output_validations: int = 0
    correction_calls: int = 0
    reassessment_calls: int = 0
    retry_count: int = 0
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    total_tokens: int | None = 0
    cached_input_tokens: int | None = 0
    reasoning_tokens: int | None = 0
    tokens_unknown: bool = False
    cached_tokens_unknown: bool = False
    reasoning_tokens_unknown: bool = False
    active_processing_seconds: float = 0.0
    wall_clock_seconds: float = 0.0
    human_waiting_seconds: float = 0.0
    ingestion_seconds: float = 0.0
    model_call_seconds: float = 0.0
    tool_seconds: float = 0.0
    validation_seconds: float = 0.0
    reporting_seconds: float = 0.0
    human_review_items: int = 0
    supported_findings: int = 0
    partially_supported_findings: int = 0
    unsupported_findings: int = 0
    ambiguous_findings: int = 0
    unresolved_ambiguities: int = 0
    citations_checked: int = 0
    citation_exact_matches: int = 0
    citation_invalid_quotations: int = 0
    citation_incorrect_pages: int = 0
    citation_ambiguous_locations: int = 0
    citation_unavailable_source: int = 0
    recursion_limit: int | None = None
    graph_execution_errors: list[str] = Field(default_factory=list)
    estimated_cost_usd: float | None = None
    cost_unknown: bool = False
    cost_model: str | None = None
    cost_assumptions: dict[str, Any] = Field(default_factory=dict)
    provider_error: str | None = None
    tracing_status: str | None = None
    tracing_failure: str | None = None
    node_execution_counts: dict[str, int] = Field(default_factory=dict)

    @field_validator(
        "llm_requests",
        "llm_successes",
        "llm_failures",
        "llm_retries",
        "review_agent_iterations",
        "langgraph_node_executions",
        "tool_calls",
        "calculator_calls",
        "page_lookups",
        "source_text_lookups",
        "validation_passes",
        "citation_validation_passes",
        "rule_coverage_validation_passes",
        "structured_output_validations",
        "correction_calls",
        "reassessment_calls",
        "retry_count",
        "human_review_items",
        "supported_findings",
        "partially_supported_findings",
        "unsupported_findings",
        "ambiguous_findings",
        "unresolved_ambiguities",
        "citations_checked",
        "citation_exact_matches",
        "citation_invalid_quotations",
        "citation_incorrect_pages",
        "citation_ambiguous_locations",
        "citation_unavailable_source",
    )
    @classmethod
    def non_negative_counter(cls, value: int) -> int:
        if value < 0:
            raise ValueError("counter must be >= 0")
        return value

    def as_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def to_execution_metrics(self) -> ExecutionMetrics:
        """Project onto the frozen core counter object used by ReviewState."""
        return ExecutionMetrics(
            llm_calls=self.llm_requests,
            tool_calls=self.tool_calls,
            input_tokens=self.input_tokens or 0,
            output_tokens=self.output_tokens or 0,
            review_iterations=self.review_agent_iterations,
            validation_passes=self.validation_passes,
            active_seconds=self.active_processing_seconds,
            estimated_cost_usd=None if self.cost_unknown else self.estimated_cost_usd,
            recursion_limit=self.recursion_limit,
            provider_error=self.provider_error,
        )


def snapshot_from_context(context: Mapping[str, Any] | None) -> ExecutionMetricsSnapshot:
    if not context:
        return ExecutionMetricsSnapshot()
    raw = context.get(METRICS_SNAPSHOT_KEY)
    if not isinstance(raw, Mapping):
        return ExecutionMetricsSnapshot()
    try:
        return ExecutionMetricsSnapshot.model_validate(dict(raw))
    except Exception:  # noqa: BLE001
        return ExecutionMetricsSnapshot()


def persist_snapshot(context: Mapping[str, Any] | None, snapshot: ExecutionMetricsSnapshot) -> dict[str, Any]:
    ctx = dict(context or {})
    ctx[METRICS_SNAPSHOT_KEY] = snapshot.as_json()
    return ctx


class MetricsCollector:
    """In-process accumulator that restores from and writes checkpoint snapshots."""

    def __init__(self, snapshot: ExecutionMetricsSnapshot | None = None) -> None:
        self._snapshot = snapshot.model_copy(deep=True) if snapshot is not None else ExecutionMetricsSnapshot()
        self._cost_total = 0.0 if not self._snapshot.cost_unknown else None
        if self._snapshot.estimated_cost_usd is not None and not self._snapshot.cost_unknown:
            self._cost_total = self._snapshot.estimated_cost_usd

    @classmethod
    def from_context(cls, context: Mapping[str, Any] | None) -> MetricsCollector:
        return cls(snapshot_from_context(context))

    @property
    def snapshot(self) -> ExecutionMetricsSnapshot:
        return self._snapshot.model_copy(deep=True)

    def restore(self, snapshot: ExecutionMetricsSnapshot | Mapping[str, Any]) -> None:
        if isinstance(snapshot, Mapping):
            snapshot = ExecutionMetricsSnapshot.model_validate(dict(snapshot))
        self._snapshot = snapshot.model_copy(deep=True)
        self._cost_total = None if snapshot.cost_unknown else (snapshot.estimated_cost_usd or 0.0)

    def set_recursion_limit(self, limit: int | None) -> None:
        self._snapshot.recursion_limit = limit

    def set_tracing(self, *, status: str | None, failure: str | None = None) -> None:
        self._snapshot.tracing_status = status
        if failure:
            self._snapshot.tracing_failure = failure

    def record_graph_error(self, category: str) -> None:
        errors = list(self._snapshot.graph_execution_errors)
        if category not in errors:
            errors.append(category)
        self._snapshot.graph_execution_errors = errors

    def record_provider_error(self, category: str) -> None:
        self._snapshot.provider_error = category

    def record_node(self, operation: str, duration_seconds: float) -> None:
        self._snapshot.langgraph_node_executions += 1
        counts = dict(self._snapshot.node_execution_counts)
        counts[operation] = counts.get(operation, 0) + 1
        self._snapshot.node_execution_counts = counts
        self._snapshot.active_processing_seconds = round(
            self._snapshot.active_processing_seconds + max(0.0, duration_seconds), 6
        )
        if operation in {"parse_document", "document_ingestion", "Document Ingestion"}:
            self._snapshot.ingestion_seconds = round(
                self._snapshot.ingestion_seconds + max(0.0, duration_seconds), 6
            )
        elif operation in {"validate_review", "citation_validation", "rule_coverage_validation"}:
            self._snapshot.validation_seconds = round(
                self._snapshot.validation_seconds + max(0.0, duration_seconds), 6
            )
        elif operation in {"generate_report", "report_generation", "Report Generation"}:
            self._snapshot.reporting_seconds = round(
                self._snapshot.reporting_seconds + max(0.0, duration_seconds), 6
            )

    def record_review_iteration(self) -> None:
        self._snapshot.review_agent_iterations += 1

    def record_llm(
        self,
        *,
        success: bool,
        retry: bool,
        duration_seconds: float,
        input_tokens: int | None,
        output_tokens: int | None,
        total_tokens: int | None,
        cached_input_tokens: int | None,
        reasoning_tokens: int | None,
        cost_usd: float | None,
        model: str | None,
        assumptions: dict[str, Any] | None = None,
        correction: bool = False,
        reassessment: bool = False,
    ) -> None:
        snap = self._snapshot
        snap.llm_requests += 1
        if retry:
            snap.llm_retries += 1
            snap.retry_count += 1
        if success:
            snap.llm_successes += 1
        else:
            snap.llm_failures += 1
        if correction:
            snap.correction_calls += 1
        if reassessment:
            snap.reassessment_calls += 1
        snap.model_call_seconds = round(snap.model_call_seconds + max(0.0, duration_seconds), 6)
        if success:
            snap.input_tokens, unknown_in = _accumulate_tokens(
                snap.input_tokens, input_tokens, snap.tokens_unknown
            )
            snap.output_tokens, unknown_out = _accumulate_tokens(
                snap.output_tokens, output_tokens, snap.tokens_unknown
            )
            if total_tokens is None and input_tokens is not None and output_tokens is not None:
                total_tokens = input_tokens + output_tokens
            snap.total_tokens, unknown_total = _accumulate_tokens(
                snap.total_tokens, total_tokens, snap.tokens_unknown
            )
            snap.tokens_unknown = snap.tokens_unknown or unknown_in or unknown_out or unknown_total
            if cached_input_tokens is None:
                snap.cached_tokens_unknown = True
                snap.cached_input_tokens = None
            elif not snap.cached_tokens_unknown:
                snap.cached_input_tokens = (snap.cached_input_tokens or 0) + cached_input_tokens
            if reasoning_tokens is None:
                snap.reasoning_tokens_unknown = True
                snap.reasoning_tokens = None
            elif not snap.reasoning_tokens_unknown:
                snap.reasoning_tokens = (snap.reasoning_tokens or 0) + reasoning_tokens
            if cost_usd is None:
                snap.cost_unknown = True
                snap.estimated_cost_usd = None
                self._cost_total = None
            elif not snap.cost_unknown:
                self._cost_total = (self._cost_total or 0.0) + cost_usd
                snap.estimated_cost_usd = round(self._cost_total, 8)
        if model:
            snap.cost_model = model
        if assumptions:
            snap.cost_assumptions = dict(assumptions)

    def record_reassessment(self) -> None:
        self._snapshot.reassessment_calls += 1

    def record_correction(self) -> None:
        self._snapshot.correction_calls += 1

    def record_tool(
        self,
        *,
        name: str,
        duration_seconds: float,
        calculator: bool = False,
        page_lookup: bool = False,
        text_lookup: bool = False,
    ) -> None:
        snap = self._snapshot
        snap.tool_calls += 1
        snap.tool_seconds = round(snap.tool_seconds + max(0.0, duration_seconds), 6)
        lowered = name.lower()
        if calculator or lowered in {"calculate", "calculator"}:
            snap.calculator_calls += 1
        if page_lookup or lowered in {"lookup_page", "page_lookup"}:
            snap.page_lookups += 1
        if text_lookup or lowered in {"find_exact_text", "exact_text_lookup"}:
            snap.source_text_lookups += 1

    def record_validation(self, *, kind: str, duration_seconds: float) -> None:
        snap = self._snapshot
        snap.validation_passes += 1
        snap.validation_seconds = round(snap.validation_seconds + max(0.0, duration_seconds), 6)
        if kind == "citation":
            snap.citation_validation_passes += 1
        elif kind == "rule_coverage":
            snap.rule_coverage_validation_passes += 1
        elif kind == "structured_output":
            snap.structured_output_validations += 1

    def record_citation_outcomes(
        self,
        *,
        checked: int,
        exact_matches: int,
        invalid_quotations: int = 0,
        incorrect_pages: int = 0,
        ambiguous_locations: int = 0,
        unavailable_source: int = 0,
    ) -> None:
        snap = self._snapshot
        snap.citations_checked += checked
        snap.citation_exact_matches += exact_matches
        snap.citation_invalid_quotations += invalid_quotations
        snap.citation_incorrect_pages += incorrect_pages
        snap.citation_ambiguous_locations += ambiguous_locations
        snap.citation_unavailable_source += unavailable_source

    def record_human_wait(self, seconds: float) -> None:
        self._snapshot.human_waiting_seconds = round(
            self._snapshot.human_waiting_seconds + max(0.0, seconds), 6
        )

    def record_wall_clock(self, seconds: float) -> None:
        self._snapshot.wall_clock_seconds = round(
            self._snapshot.wall_clock_seconds + max(0.0, seconds), 6
        )

    def record_review_outcomes(
        self,
        *,
        human_review_items: int | None = None,
        supported: int | None = None,
        partially_supported: int | None = None,
        unsupported: int | None = None,
        ambiguous: int | None = None,
        unresolved_ambiguities: int | None = None,
    ) -> None:
        snap = self._snapshot
        if human_review_items is not None:
            snap.human_review_items = human_review_items
        if supported is not None:
            snap.supported_findings = supported
        if partially_supported is not None:
            snap.partially_supported_findings = partially_supported
        if unsupported is not None:
            snap.unsupported_findings = unsupported
        if ambiguous is not None:
            snap.ambiguous_findings = ambiguous
        if unresolved_ambiguities is not None:
            snap.unresolved_ambiguities = unresolved_ambiguities


def _accumulate_tokens(
    current: int | None, incoming: int | None, already_unknown: bool
) -> tuple[int | None, bool]:
    if already_unknown or incoming is None:
        return None, True
    return (current or 0) + incoming, False
