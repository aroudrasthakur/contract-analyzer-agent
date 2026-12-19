"""Structured contract report assembly."""

from __future__ import annotations

from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractReport,
    ContractType,
    ExecutionMetrics,
    Finding,
    FindingStatus,
    OverallStatus,
)
from contract_analysis.core.state import ReviewState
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
from contract_analysis.validation.criterion_coverage import criterion_coverage_complete, incomplete_criterion_ids, open_ended_incomplete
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


def _incomplete_coverage(state: ReviewState) -> bool:
    coverage = state.get("criterion_coverage") or {}
    if coverage:
        return not criterion_coverage_complete(coverage) or bool(incomplete_criterion_ids(state)) or open_ended_incomplete(state)
    metrics = compute_coverage_metrics(state)
    return metrics.missing_evaluations > 0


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
    all_findings = [
        rec.current
        for rec in (state.get("findings") or {}).values()
        if not rec.current.retracted
    ]
    verified, unresolved = partition_verified_findings(state)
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
        contracting_parties=sorted(
            {
                *(state.get("contracting_parties") or []),
                *(
                    party
                    for finding in all_findings
                    for party in finding.affected_parties
                ),
            }
        ),
        criterion_coverage=sorted(
            (state.get("criterion_coverage") or {}).values(),
            key=lambda item: item.criterion_id,
        ),
        open_ended_findings=[
            finding
            for finding in all_findings
            if finding.finding_source.value in {"OPEN_ENDED", "BOTH"}
        ],
        analysis_fingerprint=str(state.get("analysis_fingerprint") or ""),
        cache_status=str(state.get("cache_status") or "fresh"),
        identified_risk_count=sum(
            1 for finding in all_findings if finding.status == FindingStatus.RISK_IDENTIFIED
        ),
        unresolved_ambiguity=any(
            finding.status == FindingStatus.AMBIGUOUS for finding in all_findings
        ),
        incomplete_coverage=_incomplete_coverage(state),
        unverified_evidence=any(
            finding.status == FindingStatus.UNVERIFIED for finding in all_findings
        ),
    )
    # #region agent log
    try:
        import json as _json_dbg, time as _time_dbg
        with open(r"c:\Users\aroud\OneDrive\Documents\GitHub\Website\contract-analyzer-agent\.cursor\debug-ad57b3.log", "a", encoding="utf-8") as _f:
            _f.write(_json_dbg.dumps({"sessionId": "ad57b3", "hypothesisId": "D", "location": "report.py:build_report", "message": "report metadata and findings", "data": {"classification": classification.primary_type.value, "classification_explanation": classification.explanation, "report_parties": report.contracting_parties, "state_has_parties_field": "contracting_parties" in state, "finding_count": len(all_findings), "finding_titles": [item.title for item in all_findings], "verified_count": len(verified), "unresolved_count": len(unresolved), "overall_status": report.overall_analysis_status.value, "coverage_pct": getattr(metrics, "pct_applicable_evaluated", None)}, "timestamp": int(_time_dbg.time() * 1000)}) + "\n")
    except Exception:
        pass
    # #endregion
    _observe_report(report)
    return report


def build_report_view(state: ReviewState) -> ReportView:
    report = build_report(state)
    document = state.get("document")
    findings = [rec.current for rec in (state.get("findings") or {}).values()]
    parties: list[str] = list(report.contracting_parties)
    calculations: list[str] = []
    evidence_refs: list[str] = []
    findings_by_category: dict[str, list[Finding]] = {}
    for finding in sort_findings(findings):
        for party in finding.affected_parties:
            if party not in parties:
                parties.append(party)
        category = category_for_rule(finding.rule_id)
        findings_by_category.setdefault(category, []).append(finding)
        for calc in finding.calculation_records:
            calculations.append(
                f"{finding.finding_id}: {calc.operation} -> {calc.result} {calc.unit}".strip()
            )
        for ev in finding.evidence:
            evidence_refs.append(
                f"{finding.finding_id} p.{ev.page_number} "
                f"{ev.start_offset}-{ev.end_offset}: {ev.exact_quote}"
            )

    extraction_quality: list[str] = []
    if document is not None:
        for page in document.pages:
            extraction_quality.append(
                f"page {page.page_number}: {page.extraction_status.value}"
            )
        extraction_quality.extend(document.extraction_warnings)

    verification_outcomes: list[str] = []
    for fid, result in sorted((state.get("verification_results") or {}).items()):
        verification_outcomes.append(f"{fid}: {result.verdict.value} — {result.explanation}")
    for finding in findings:
        if finding.verification_status is not None:
            verification_outcomes.append(
                f"{finding.finding_id}: {finding.verification_status.value}"
            )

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

    return ReportView(
        report=report,
        run_status=determine_run_status(state),
        parties=parties,
        purpose_and_scope=purpose,
        extraction_quality=extraction_quality,
        evidence_references=evidence_refs,
        verification_outcomes=list(dict.fromkeys(verification_outcomes)),
        company_policy_evaluations=policy_lines,
        unresolved_material_issues=unresolved_issues,
        human_review_items=sorted(
            (state.get("human_review_items") or {}).values(),
            key=lambda item: item.review_id,
        ),
        human_decisions=list(report.human_decisions),
        extra_metrics=extra_metrics,
        risk_detail=aggregate_risks_detailed(state),
        findings_by_category=findings_by_category,
        calculations=calculations,
    )
