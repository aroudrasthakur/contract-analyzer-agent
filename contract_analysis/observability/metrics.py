"""Deterministic run metrics derived from final analysis state.

These are process/coverage indicators computed by code (no LLM judges). They are
*not* accuracy measures. Rates always carry an explicit numerator and
denominator and are ``None`` when the denominator is zero or data is missing.
Keys are stable so future dataset experiments can reuse
``compute_deterministic_metrics`` as a deterministic evaluator.
"""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.models import (
    CriterionEvaluationStatus,
    DecisionType,
    IssueType,
    TaskOutcome,
    Verdict,
)
from contract_analysis.observability.stats import TraceStats

METRIC_SCHEMA_VERSION = "1"
SUBSTANTIVE_MIN_CHARS = 20

RATE_KEYS = (
    "rule_coverage_rate",
    "clause_review_coverage_rate",
    "criterion_evaluation_coverage_rate",
    "citation_validity_rate",
    "semantic_verification_rate",
    "retrieval_cache_hit_rate",
)
VALUE_KEYS = (
    "unresolved_finding_count",
    "human_escalation_count",
    "replanning_round_count",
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


def _applicable_rule_ids(state: Mapping[str, Any]) -> list[str]:
    rule_ids = {r.rule_id for r in _get(state, "review_rules", [])}
    assignments = _get(state, "rule_assignments", {})
    return sorted(
        rid for rid, a in assignments.items() if a.applicable and (not rule_ids or rid in rule_ids)
    )


def _current_findings(state: Mapping[str, Any]) -> list[Any]:
    return [record.current for record in _get(state, "findings", {}).values()]


def _clause_review(state: Mapping[str, Any]) -> dict[str, Any]:
    chunks = _get(state, "clause_chunks", [])
    substantive = [c.chunk_id for c in chunks if len(c.text.strip()) >= SUBSTANTIVE_MIN_CHARS]
    if not chunks:
        return rate(None, None)
    reviewed: set[str] = set()
    for finding in _current_findings(state):
        reviewed.update(finding.related_chunk_ids)
        reviewed.update(finding.reviewed_chunk_ids)
        reviewed.update(ev.chunk_id for ev in finding.evidence)
    plan = _get(state, "plan")
    outcomes = _get(state, "task_outcomes", {})
    if plan is not None:
        for task in plan.tasks:
            if outcomes.get(task.task_id) == TaskOutcome.SUCCESS.value:
                reviewed.update(task.initial_chunk_ids)
                reviewed.update(task.reviewed_chunk_ids)
    return rate(sum(1 for cid in substantive if cid in reviewed), len(substantive))


def _criterion_coverage(state: Mapping[str, Any], applicable: list[str]) -> dict[str, Any]:
    rules = {r.rule_id: r for r in _get(state, "review_rules", [])}
    expected = {
        (rid, idx) for rid in applicable if rid in rules for idx in range(len(rules[rid].criteria))
    }
    if not rules:
        return rate(None, None)
    assessed: set[tuple[str, int]] = set()
    for finding in _current_findings(state):
        for assessment in finding.criterion_assessments:
            key = (assessment.rule_id, assessment.criterion_index)
            if key in expected and assessment.evaluation_status != CriterionEvaluationStatus.UNKNOWN:
                assessed.add(key)
    return rate(len(assessed), len(expected))


def _citation_validity(state: Mapping[str, Any]) -> dict[str, Any]:
    findings = _current_findings(state)
    if not findings:
        return rate(None, None)
    total = sum(len(f.evidence) for f in findings)
    current_ids = {f.finding_id for f in findings}
    invalid = sum(
        1
        for issue in _get(state, "validation_issues", {}).values()
        if issue.issue_type == IssueType.INVALID_CITATION and issue.finding_id in current_ids
    )
    invalid = min(invalid, total)
    return rate(total - invalid, total)


def _semantic_verification(state: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    findings = _current_findings(state)
    results = _get(state, "verification_results", {})
    breakdown = {verdict.value: 0 for verdict in Verdict}
    breakdown["NOT_VERIFIED"] = 0
    for finding in findings:
        result = results.get(finding.finding_id)
        if result is None:
            breakdown["NOT_VERIFIED"] += 1
        else:
            breakdown[result.verdict.value] += 1
    if not findings:
        return rate(None, None), breakdown
    supported = breakdown[Verdict.SUPPORTED.value] + breakdown[Verdict.PARTIALLY_SUPPORTED.value]
    return rate(supported, len(findings)), breakdown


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


def _retrieval_cache(stats: TraceStats | None) -> dict[str, Any]:
    if stats is None:
        return rate(None, None)
    snap = stats.snapshot()
    return rate(snap["search_cache_hits"], snap["search_calls"])


def compute_deterministic_metrics(
    state: Mapping[str, Any],
    *,
    stats: TraceStats | None = None,
) -> dict[str, Any]:
    """Compute the deterministic metric set from (partial or final) analysis state."""
    applicable = _applicable_rule_ids(state)
    findings_by_rule: set[str] = {f.rule_id for f in _current_findings(state)}
    rules_known = bool(_get(state, "rule_assignments", {}))
    semantic, verdicts = _semantic_verification(state)
    budget = _get(state, "execution_budget")
    document = _get(state, "document")

    metrics: dict[str, Any] = {
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "analysis_id": _get(state, "analysis_id"),
        "document_id": document.document_id if document is not None else None,
        "rule_coverage_rate": rate(
            sum(1 for rid in applicable if rid in findings_by_rule) if rules_known else None,
            len(applicable) if rules_known else None,
        ),
        "clause_review_coverage_rate": _clause_review(state),
        "criterion_evaluation_coverage_rate": _criterion_coverage(state, applicable),
        "citation_validity_rate": _citation_validity(state),
        "semantic_verification_rate": semantic,
        "verification_breakdown": verdicts,
        "retrieval_cache_hit_rate": _retrieval_cache(stats),
        "unresolved_finding_count": _unresolved_count(state),
        "human_escalation_count": len(_get(state, "human_review_items", {})),
        "replanning_round_count": budget.replanning_rounds if budget is not None else None,
        "total_tokens": (budget.input_tokens + budget.output_tokens) if budget is not None else None,
        "estimated_cost_usd": stats.estimated_cost() if stats is not None else None,
        "estimated_cost_is_estimate": True,
        "active_execution_seconds": (
            round(budget.active_processing_seconds, 3) if budget is not None else None
        ),
        "guardrail_termination_status": (
            (budget.termination_reason or "none") if budget is not None else None
        ),
    }
    return metrics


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
