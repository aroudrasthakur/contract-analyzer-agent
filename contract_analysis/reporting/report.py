"""Structured contract report assembly."""

from __future__ import annotations

from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractReport,
    ContractType,
    ExecutionMetrics,
    Finding,
    current_semantic_verification,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.human_review.prepare import pending_review_items
from contract_analysis.reporting.canonical import (
    canonical_finding,
    canonical_findings,
    established_parties,
    finding_citation_validity,
)
from contract_analysis.reporting.risks import aggregate_risks_detailed
from contract_analysis.reporting.sorting import (
    category_for_rule,
    findings_for_category_bucket,
    sort_findings,
)
from contract_analysis.reporting.status import determine_overall_status, determine_run_status
from contract_analysis.reporting.summary import (
    build_executive_summary,
    partition_verified_findings,
)
from contract_analysis.reporting.view import ReportView
from contract_analysis.validation.coverage import compute_coverage_metrics
from contract_analysis.validation.policy import evaluate_company_policies


def resolve_classification(state: ReviewState) -> ContractClassification:
    """Return classification from state or a partial-analysis fallback."""
    classification = state.get("classification")
    if classification is not None:
        return classification
    errors = state.get("errors") or []
    detail = "; ".join(errors[:3]) if errors else "Review did not record a classification."
    return ContractClassification(
        primary_type=ContractType.UNKNOWN,
        confidence=Confidence.LOW,
        explanation=f"Classification unavailable for final report. {detail}",
        evidence=[],
    )


def _observe_report(report: ContractReport) -> None:
    try:
        from contract_analysis.observability import record_event
        from contract_analysis.observability.summaries import report_summary
    except Exception:
        return
    try:
        summary = report_summary(report)
        record_event("Report Summary", summary)
    except Exception:
        return


def build_report(state: ReviewState) -> ContractReport:
    document = state.get("document")
    if document is None:
        raise ValueError("build_report requires a parsed document in state")

    classification = resolve_classification(state)
    metrics = compute_coverage_metrics(state)
    all_findings = canonical_findings(state)
    verified, unresolved = partition_verified_findings(state)
    results = state.get("verification_results") or {}
    verified = [canonical_finding(finding, results) for finding in verified]
    unresolved = [canonical_finding(finding, results) for finding in unresolved]
    execution_metrics = state.get("execution_metrics") or ExecutionMetrics()

    report = ContractReport(
        analysis_id=state.get("analysis_id", ""),
        document_id=document.document_id,
        filename=document.filename,
        classification=classification,
        executive_summary=build_executive_summary(
            state, metrics=metrics, verified=verified, unresolved=unresolved
        ),
        financial_findings=findings_for_category_bucket(all_findings, "financial"),
        obligations_findings=findings_for_category_bucket(all_findings, "obligations"),
        legal_risk_findings=findings_for_category_bucket(all_findings, "legal_risk"),
        lifecycle_findings=findings_for_category_bucket(all_findings, "lifecycle"),
        completeness_findings=findings_for_category_bucket(all_findings, "completeness"),
        rule_coverage=list(metrics.rule_entries),
        verified_findings=verified,
        unresolved_findings=unresolved,
        human_decisions=sorted(
            (state.get("human_decisions") or {}).values(),
            key=lambda d: d.review_id,
        ),
        extraction_warnings=list(document.extraction_warnings),
        execution_metrics=execution_metrics,
        overall_analysis_status=determine_overall_status(state),
    )
    _observe_report(report)
    return report


def build_report_view(state: ReviewState) -> ReportView:
    report = build_report(state)
    document = state.get("document")
    findings = canonical_findings(state)
    parties = established_parties(state)
    calculations: list[str] = []
    evidence_refs: list[str] = []
    findings_by_category: dict[str, list[Finding]] = {}
    issues = state.get("validation_issues") or {}
    results = state.get("verification_results") or {}
    for finding in sort_findings(findings):
        category = category_for_rule(finding.rule_id)
        findings_by_category.setdefault(category, []).append(finding)
        for calc in finding.calculation_records:
            calculations.append(
                f"{finding.finding_id}: {calc.operation} -> {calc.result} {calc.unit}".strip()
            )
        citation = finding_citation_validity(finding, issues)
        for ev in finding.evidence:
            evidence_refs.append(
                f"{finding.finding_id} p.{ev.page_number} "
                f"{ev.start_offset}-{ev.end_offset}: {ev.exact_quote} "
                f"[citation {ev.citation_match.value}]"
            )
        if finding.evidence:
            evidence_refs.append(
                f"{finding.finding_id} citation validity: {citation.value}"
            )

    extraction_quality: list[str] = []
    if document is not None:
        for page in document.pages:
            extraction_quality.append(
                f"page {page.page_number}: {page.extraction_status.value}"
            )
        extraction_quality.extend(document.extraction_warnings)

    verification_outcomes: list[str] = []
    for finding in sort_findings(findings):
        verdict = current_semantic_verification(finding, results)
        stored = results.get(finding.finding_id)
        explanation = stored.explanation if stored is not None else ""
        verdict_text = verdict.value if verdict is not None else "NOT_REVIEWED"
        line = f"{finding.finding_id}: {verdict_text}"
        if explanation:
            line = f"{line} — {explanation}"
        verification_outcomes.append(line)

    policy_lines = [
        f"{outcome.policy_id}: {outcome.outcome.value} — {outcome.explanation}"
        for outcome in evaluate_company_policies(state)
    ]
    unresolved_issues = [
        f"{finding.finding_id}: {finding.title}"
        for finding in report.unresolved_findings
    ]
    extra_metrics: dict[str, object] = {}
    metrics = state.get("execution_metrics")
    if metrics is not None:
        extra_metrics = metrics.model_dump(mode="json")
    extra_metrics["recursion_limit"] = state.get("recursion_limit")
    extra_metrics["run_status"] = determine_run_status(state).value
    context = state.get("observability_context") or {}
    if context:
        extra_metrics["observability_keys"] = sorted(context)

    purpose = ""
    classification = state.get("classification")
    if classification is not None:
        purpose = classification.explanation

    pending_items = []
    try:
        pending_items = pending_review_items(state)
    except Exception:
        pending_items = []

    return ReportView(
        report=report,
        run_status=determine_run_status(state),
        parties=parties,
        purpose_and_scope=purpose,
        extraction_quality=extraction_quality,
        evidence_references=evidence_refs,
        verification_outcomes=verification_outcomes,
        company_policy_evaluations=policy_lines,
        unresolved_material_issues=unresolved_issues,
        human_review_items=pending_items,
        human_decisions=list(report.human_decisions),
        extra_metrics=extra_metrics,
        risk_detail=aggregate_risks_detailed(state),
        findings_by_category=findings_by_category,
        calculations=calculations,
    )
