"""Overall analysis status determination."""

from __future__ import annotations

from contract_analysis.core.models import (
    AnalysisRunStatus,
    DecisionType,
    ExtractionStatus,
    FindingStatus,
    HumanResolutionStatus,
    IssueType,
    OverallStatus,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.validation.coverage import compute_coverage_metrics
from contract_analysis.validation.criterion_coverage import (
    criterion_coverage_complete,
    missing_criterion_ids,
    incomplete_criterion_ids,
    open_ended_incomplete,
)


def determine_overall_status(state: ReviewState) -> OverallStatus:
    return _determine_review_status(state)


def determine_run_status(state: ReviewState) -> AnalysisRunStatus:
    """Execution lifecycle, including AWAITING_HUMAN. Distinct from OverallStatus."""
    explicit = state.get("run_status")
    if explicit in (
        AnalysisRunStatus.FAILED,
        AnalysisRunStatus.INCOMPLETE,
        AnalysisRunStatus.AWAITING_HUMAN,
    ):
        return explicit
    pending = prepare_pending_human(state)
    if pending:
        return AnalysisRunStatus.AWAITING_HUMAN
    overall = _determine_review_status(state)
    if overall == OverallStatus.FAILED:
        return AnalysisRunStatus.FAILED
    if overall in {OverallStatus.PARTIAL, OverallStatus.INCOMPLETE}:
        return AnalysisRunStatus.INCOMPLETE
    return AnalysisRunStatus.COMPLETE


def _determine_review_status(state: ReviewState) -> OverallStatus:
    document = state.get("document")
    if document is None:
        return OverallStatus.FAILED

    run_status = state.get("run_status")
    errors = [e.lower() for e in (state.get("errors") or [])]
    failed_markers = (
        "ingestion",
        "parse",
        "unsupported",
        "unrecoverable",
        "graphrecursion",
        "recursion",
    )
    if run_status == AnalysisRunStatus.FAILED:
        return OverallStatus.FAILED
    if any(any(marker in err for marker in failed_markers[:3]) for err in errors):
        findings = state.get("findings") or {}
        if not findings:
            return OverallStatus.FAILED

    metrics = compute_coverage_metrics(state)
    findings = {
        fid: rec
        for fid, rec in (state.get("findings") or {}).items()
        if not rec.current.retracted
    }
    incomplete_execution = run_status == AnalysisRunStatus.INCOMPLETE or any(
        "recursion" in err or "incomplete" in err for err in errors
    )
    criterion_coverage = state.get("criterion_coverage") or {}
    if criterion_coverage:
        coverage_gap = (not criterion_coverage_complete(criterion_coverage)
                        or bool(incomplete_criterion_ids(state))
                        or open_ended_incomplete(state))
    else:
        coverage_gap = metrics.missing_evaluations > 0 or (
            metrics.applicable_rules > 0 and metrics.pct_applicable_evaluated < 100.0
        )
    invalid_citations = any(
        issue.issue_type == IssueType.INVALID_CITATION
        and not str(issue.explanation).startswith("Resolved:")
        for issue in (state.get("validation_issues") or {}).values()
    )
    extraction_gap = any(
        page.extraction_status in (ExtractionStatus.PARTIAL, ExtractionStatus.UNREADABLE)
        for page in document.pages
    ) or any(
        issue.issue_type == IssueType.EXTRACTION_FAILURE
        for issue in (state.get("validation_issues") or {}).values()
    )

    pending_review = bool(prepare_pending_human(state)) or run_status == AnalysisRunStatus.AWAITING_HUMAN

    if incomplete_execution or coverage_gap or invalid_citations or extraction_gap:
        if not findings and (run_status == AnalysisRunStatus.FAILED or not document.pages):
            return OverallStatus.FAILED
        return OverallStatus.INCOMPLETE

    if pending_review:
        return OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES

    unresolved_decisions = any(
        d.decision_type == DecisionType.LEAVE_UNRESOLVED
        for d in (state.get("human_decisions") or {}).values()
    )
    unresolved_findings = any(
        rec.current.status in (FindingStatus.AMBIGUOUS, FindingStatus.UNVERIFIED)
        or rec.current.human_resolution
        in (HumanResolutionStatus.PENDING, HumanResolutionStatus.UNRESOLVED)
        for rec in findings.values()
    )
    if unresolved_decisions or unresolved_findings:
        return OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES

    return OverallStatus.COMPLETE


def prepare_pending_human(state: ReviewState) -> list[str]:
    from contract_analysis.human_review.prepare import pending_review_items

    return [item.review_id for item in pending_review_items(state)]
