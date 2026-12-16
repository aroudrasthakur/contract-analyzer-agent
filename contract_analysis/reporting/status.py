"""Overall analysis status determination."""

from __future__ import annotations

from contract_analysis.core.models import (
    DecisionType,
    FindingStatus,
    OverallStatus,
    Severity,
    TaskOutcome,
)
from contract_analysis.runtime.termination import TerminationReason
from contract_analysis.core.state import AnalysisState
from contract_analysis.validation.coverage import compute_coverage_metrics


def determine_overall_status(state: AnalysisState) -> OverallStatus:
    document = state.get("document")
    if document is None:
        return OverallStatus.FAILED
    errors = state.get("errors") or []
    if any("ingestion" in e.lower() or "parse" in e.lower() for e in errors):
        return OverallStatus.FAILED

    metrics = compute_coverage_metrics(state)
    budget = state.get("execution_budget")
    reason = budget.termination_reason if budget is not None else None
    # Human review sets this reason before the reviewer answers. A recorded
    # decision should not by itself keep the report partial.
    terminated = bool(reason) and reason != TerminationReason.HUMAN_JUDGMENT_REQUIRED

    findings = state.get("findings") or {}
    task_outcomes = state.get("task_outcomes") or {}
    if (
        terminated
        and not findings
        and task_outcomes
        and all(outcome != TaskOutcome.SUCCESS.value for outcome in task_outcomes.values())
    ):
        return OverallStatus.FAILED

    applicable_gaps = metrics.missing_evaluations > 0 or (
        metrics.applicable_rules > 0
        and metrics.pct_applicable_evaluated < 100.0
    )
    if applicable_gaps or terminated:
        return OverallStatus.PARTIAL

    unresolved_validation = any(
        issue.requires_human_review
        for issue in (state.get("validation_issues") or {}).values()
    )
    ambiguous_findings = any(
        rec.current.status == FindingStatus.AMBIGUOUS
        for rec in (state.get("findings") or {}).values()
    )
    unresolved_decisions = any(
        d.decision_type == DecisionType.LEAVE_UNRESOLVED
        for d in (state.get("human_decisions") or {}).values()
    )
    pending_review = bool(prepare_pending_human(state))

    if unresolved_validation or ambiguous_findings or unresolved_decisions or pending_review:
        if applicable_gaps:
            return OverallStatus.PARTIAL
        return OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES

    high_open = any(
        rec.current.status == FindingStatus.UNVERIFIED
        and rec.current.severity in (Severity.HIGH, Severity.CRITICAL)
        for rec in (state.get("findings") or {}).values()
    )
    if high_open:
        return OverallStatus.PARTIAL

    return OverallStatus.COMPLETE


def prepare_pending_human(state: AnalysisState) -> list[str]:
    from contract_analysis.human_review.prepare import prepare_review_items

    items = prepare_review_items(state)
    decided = set((state.get("human_decisions") or {}).keys())
    return [i.review_id for i in items if i.review_id not in decided]