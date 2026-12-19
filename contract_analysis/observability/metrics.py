"""Deterministic run metrics derived from final analysis state.

These are process/coverage indicators computed by code (no LLM judges). They are
*not* accuracy measures. Rates always carry an explicit numerator and
denominator and are ``None`` when the denominator is zero or data is missing.
Keys are stable so future dataset experiments can reuse
``compute_deterministic_metrics`` as a deterministic evaluator.
"""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.models import DecisionType
from contract_analysis.observability.snapshot import snapshot_from_context
from contract_analysis.observability.stats import TraceStats
from contract_analysis.validation.metrics import (
    citation_validation_metrics,
    review_coverage_metrics,
    semantic_review_counts,
)

METRIC_SCHEMA_VERSION = "2"
REVIEW_METRIC_SCHEMA_VERSION = "2"

RATE_KEYS = (
    "rule_coverage_rate",
    "clause_review_coverage_rate",
    "criterion_evaluation_coverage_rate",
    "citation_validity_rate",
    "semantic_verification_rate",
)
VALUE_KEYS = (
    "unresolved_finding_count",
    "human_escalation_count",
    "reassessment_round_count",
    "total_tokens",
    "estimated_cost_usd",
    "active_execution_seconds",
    "guardrail_termination_status",
)
METRIC_KEYS = RATE_KEYS + VALUE_KEYS


def rate(numerator: int | None, denominator: int | None) -> dict[str, Any]:
    if numerator is None or denominator is None or denominator <= 0:
        return {"value": None, "numerator": numerator, "denominator": denominator}
    return {
        "value": round(numerator / denominator, 4),
        "numerator": numerator,
        "denominator": denominator,
    }


def _get(state: Mapping[str, Any], key: str, default: Any = None) -> Any:
    value = state.get(key) if hasattr(state, "get") else None
    return default if value is None else value


def _unresolved_count(state: Mapping[str, Any]) -> int | None:
    report = _get(state, "final_report")
    if report is not None:
        return len(report.unresolved_findings)
    items = _get(state, "human_review_items", {})
    decisions = _get(state, "human_decisions", {})
    if not _get(state, "findings", {}) and not items:
        return None
    unresolved: set[str] = set()
    for review_id, item in items.items():
        decision = decisions.get(review_id)
        if decision is None or decision.decision_type == DecisionType.LEAVE_UNRESOLVED:
            unresolved.update(item.related_finding_ids or [review_id])
    return len(unresolved)


def _criterion_coverage_rate(state: Mapping[str, Any]) -> dict[str, Any]:
    coverage = _get(state, "criterion_coverage", {}) or {}
    if not coverage:
        return rate(None, None)
    assessed = sum(
        1
        for entry in coverage.values()
        if getattr(entry, "coverage_state", None) is not None
        and str(getattr(entry.coverage_state, "value", entry.coverage_state))
        in {"ASSESSED", "NOT_APPLICABLE", "UNVERIFIED"}
    )
    return rate(assessed, len(coverage))


def compute_review_metrics(
    state: Mapping[str, Any],
    *,
    stats: TraceStats | None = None,
) -> dict[str, Any]:
    """Deterministic metrics for the single-reviewer graph. Informational only."""
    snapshot = snapshot_from_context(_get(state, "observability_context", {}))
    core_metrics = _get(state, "execution_metrics")
    coverage = review_coverage_metrics(state)
    citations = citation_validation_metrics(state)
    semantic = semantic_review_counts(state)
    document = _get(state, "document")
    applicable = coverage.applicable_rules
    reviewed = coverage.reviewed_rules
    citation_rate = rate(
        citations.exact_matches if citations.citations_checked else None,
        citations.citations_checked if citations.citations_checked else None,
    )
    semantic_supported = semantic["supported"] + semantic["partially_supported"]
    finding_count = sum(semantic.values())
    total_tokens = snapshot.total_tokens
    if total_tokens is None and not snapshot.tokens_unknown and core_metrics is not None:
        total_tokens = core_metrics.input_tokens + core_metrics.output_tokens
    metrics: dict[str, Any] = {
        "metric_schema_version": REVIEW_METRIC_SCHEMA_VERSION,
        "analysis_id": _get(state, "analysis_id"),
        "document_id": document.document_id if document is not None else None,
        "architecture_version": _get(state, "architecture_version"),
        "rule_coverage_rate": rate(reviewed if applicable else None, applicable if applicable else None),
        "citation_validity_rate": citation_rate,
        "semantic_verification_rate": rate(
            semantic_supported if finding_count else None,
            finding_count if finding_count else None,
        ),
        "verification_breakdown": semantic,
        "llm_requests": snapshot.llm_requests or (core_metrics.llm_calls if core_metrics else 0),
        "review_agent_iterations": snapshot.review_agent_iterations
        or (core_metrics.review_iterations if core_metrics else 0),
        "langgraph_node_executions": snapshot.langgraph_node_executions,
        "tool_calls": snapshot.tool_calls or (core_metrics.tool_calls if core_metrics else 0),
        "calculator_calls": snapshot.calculator_calls,
        "source_text_lookups": snapshot.source_text_lookups,
        "page_lookups": snapshot.page_lookups,
        "validation_passes": snapshot.validation_passes
        or (core_metrics.validation_passes if core_metrics else 0),
        "correction_calls": snapshot.correction_calls,
        "reassessment_calls": snapshot.reassessment_calls,
        "retry_count": snapshot.retry_count,
        "input_tokens": snapshot.input_tokens,
        "output_tokens": snapshot.output_tokens,
        "total_tokens": total_tokens,
        "cached_input_tokens": snapshot.cached_input_tokens,
        "reasoning_tokens": snapshot.reasoning_tokens,
        "tokens_unknown": snapshot.tokens_unknown,
        "estimated_cost_usd": None if snapshot.cost_unknown else snapshot.estimated_cost_usd,
        "estimated_cost_is_estimate": True,
        "cost_assumptions": snapshot.cost_assumptions,
        "active_execution_seconds": snapshot.active_processing_seconds
        or (core_metrics.active_seconds if core_metrics else None),
        "wall_clock_seconds": snapshot.wall_clock_seconds,
        "human_waiting_seconds": snapshot.human_waiting_seconds,
        "model_call_seconds": snapshot.model_call_seconds,
        "tool_seconds": snapshot.tool_seconds,
        "validation_seconds": snapshot.validation_seconds,
        "ingestion_seconds": snapshot.ingestion_seconds,
        "reporting_seconds": snapshot.reporting_seconds,
        "human_review_items": snapshot.human_review_items
        or len(_get(state, "human_review_items", {})),
        "supported_findings": snapshot.supported_findings or semantic["supported"],
        "unsupported_findings": snapshot.unsupported_findings or semantic["unsupported"],
        "unresolved_ambiguities": snapshot.unresolved_ambiguities,
        "citation_validation": citations.as_trace_outputs(),
        "rule_coverage": coverage.as_trace_outputs(),
        "recursion_limit": snapshot.recursion_limit
        or _get(state, "recursion_limit")
        or (core_metrics.recursion_limit if core_metrics else None),
        "graph_execution_errors": list(snapshot.graph_execution_errors),
        "provider_error": snapshot.provider_error
        or (core_metrics.provider_error if core_metrics else None),
        "tracing_status": snapshot.tracing_status,
        "tracing_failure": snapshot.tracing_failure,
        "guardrail_termination_status": "none",
        "unresolved_finding_count": _unresolved_count(state),
        "human_escalation_count": len(_get(state, "human_review_items", {})),
        "reassessment_round_count": snapshot.reassessment_calls,
        "clause_review_coverage_rate": rate(None, None),
        "criterion_evaluation_coverage_rate": _criterion_coverage_rate(state),
    }
    if stats is not None and metrics["estimated_cost_usd"] is None:
        metrics["estimated_cost_usd"] = stats.estimated_cost()
    return metrics


def compute_deterministic_metrics(
    state: Mapping[str, Any],
    *,
    stats: TraceStats | None = None,
) -> dict[str, Any]:
    """Compute the deterministic metric set from (partial or final) review state."""
    return compute_review_metrics(state, stats=stats)


def flatten_metric_values(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Top-level ``metric.<key>`` values for run-metadata filtering."""
    flat: dict[str, Any] = {}
    for key in METRIC_KEYS:
        entry = metrics.get(key)
        flat[f"metric.{key}"] = entry.get("value") if isinstance(entry, dict) else entry
    return flat


def feedback_items(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Feedback records for the root run; metrics with no value are skipped."""
    items: list[dict[str, Any]] = []
    for key in RATE_KEYS:
        entry = metrics.get(key) or {}
        value = entry.get("value")
        if value is None:
            continue
        items.append(
            {
                "key": key,
                "score": value,
                "value": {"numerator": entry["numerator"], "denominator": entry["denominator"]},
                "comment": (
                    f"Deterministic {entry['numerator']}/{entry['denominator']}; "
                    "process coverage indicator, not an accuracy measure."
                ),
            }
        )
    for key in VALUE_KEYS:
        value = metrics.get(key)
        if value is None:
            continue
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        score: float | int | None = None
        payload: Any = value
        if numeric:
            # LangSmith feedback scores must stay within +/- 99999.9999.
            if abs(float(value)) <= 99_999.9999:
                score = value
            else:
                payload = {"count": value}
        items.append(
            {
                "key": key,
                "score": score,
                "value": payload if numeric else value,
                "comment": (
                    "Estimated from static list prices."
                    if key == "estimated_cost_usd"
                    else "Deterministic value computed from final analysis state."
                ),
            }
        )
    return items
