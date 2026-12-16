"""Structured contract report assembly."""

from __future__ import annotations

from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractReport,
    ContractType,
    SpecialistRole,
)
from contract_analysis.core.state import AnalysisState
from contract_analysis.reporting.sorting import findings_for_role
from contract_analysis.reporting.status import determine_overall_status
from contract_analysis.reporting.summary import (
    build_executive_summary,
    partition_verified_findings,
)
from contract_analysis.validation.coverage import compute_coverage_metrics


def resolve_classification(state: AnalysisState) -> ContractClassification:
    """Return classification from state, plan, or a partial-analysis fallback."""
    classification = state.get("classification")
    if classification is not None:
        return classification
    plan = state.get("plan")
    if plan is not None and plan.classification is not None:
        return plan.classification
    errors = state.get("errors") or []
    detail = "; ".join(errors[:3]) if errors else "Planning did not complete."
    return ContractClassification(
        primary_type=ContractType.UNKNOWN,
        confidence=Confidence.LOW,
        explanation=f"Classification unavailable for final report. {detail}",
        evidence=[],
    )


def build_report(state: AnalysisState) -> ContractReport:
    document = state.get("document")
    if document is None:
        raise ValueError("build_report requires a parsed document in state")

    classification = resolve_classification(state)

    metrics = compute_coverage_metrics(state)
    all_findings = [rec.current for rec in (state.get("findings") or {}).values()]
    verified, unresolved = partition_verified_findings(state)

    budget = state.get("execution_budget")
    if budget is None:
        from contract_analysis.core.state import initial_execution_budget

        budget = initial_execution_budget()

    report = ContractReport(
        analysis_id=state.get("analysis_id", ""),
        document_id=document.document_id,
        filename=document.filename,
        classification=classification,
        executive_summary=build_executive_summary(
            state, metrics=metrics, verified=verified, unresolved=unresolved
        ),
        financial_findings=findings_for_role(all_findings, SpecialistRole.FINANCIAL),
        obligations_findings=findings_for_role(all_findings, SpecialistRole.OBLIGATIONS),
        legal_risk_findings=findings_for_role(all_findings, SpecialistRole.LEGAL_RISK),
        lifecycle_findings=findings_for_role(all_findings, SpecialistRole.LIFECYCLE),
        completeness_findings=findings_for_role(
            all_findings, SpecialistRole.COMPLETENESS
        ),
        rule_coverage=list(metrics.rule_entries),
        verified_findings=verified,
        unresolved_findings=unresolved,
        human_decisions=sorted(
            (state.get("human_decisions") or {}).values(),
            key=lambda d: d.review_id,
        ),
        extraction_warnings=list(document.extraction_warnings),
        execution_metrics=budget,
        overall_analysis_status=determine_overall_status(state),
    )
    return report