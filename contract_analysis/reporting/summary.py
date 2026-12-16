"""Deterministic executive summary construction."""

from __future__ import annotations

from contract_analysis.core.models import Finding, FindingStatus, Severity, Verdict
from contract_analysis.core.state import AnalysisState
from contract_analysis.reporting.risks import aggregate_risks_detailed
from contract_analysis.reporting.sorting import sort_findings
from contract_analysis.validation.metrics import CoverageMetrics
from contract_analysis.validation.policy import PolicyOutcome, evaluate_company_policies


def build_executive_summary(
    state: AnalysisState,
    *,
    metrics: CoverageMetrics,
    verified: list[Finding],
    unresolved: list[Finding],
) -> str:
    classification = state.get("classification")
    lines: list[str] = []

    if classification:
        lines.append(
            f"Contract type: {classification.primary_type.value} "
            f"(confidence: {classification.confidence.value})."
        )
        if classification.explanation:
            lines.append(classification.explanation)

    risks = aggregate_risks_detailed(state)
    if risks.aggregation.overall_level != Severity.NONE:
        lines.append(
            f"Highest aggregated risk level: {risks.aggregation.overall_level.value}."
        )
    verified_risks = [
        f
        for f in verified
        if f.status == FindingStatus.RISK_IDENTIFIED
        and f.severity in (Severity.HIGH, Severity.CRITICAL, Severity.MEDIUM)
    ]
    for finding in sort_findings(verified_risks)[:5]:
        lines.append(
            f"Verified risk ({finding.severity.value}): {finding.title} — {finding.observation}"
        )

    obligations = [
        f for f in verified if f.status in (FindingStatus.CLEAR, FindingStatus.MISSING)
    ]
    for finding in sort_findings(obligations)[:3]:
        lines.append(f"Obligation note: {finding.title} — {finding.observation}")

    if unresolved:
        lines.append("Unresolved issues requiring attention:")
        for finding in sort_findings(unresolved)[:5]:
            lines.append(f"  - {finding.title}: {finding.reasoning}")

    policies = evaluate_company_policies(state)
    if policies:
        lines.append("Company policy evaluation (separate from contractual findings):")
        for outcome in policies:
            lines.append(f"  - {outcome.policy_id}: {outcome.outcome.value} — {outcome.explanation}")

    lines.append(_coverage_sentence(metrics))
    return "\n".join(lines)


def _coverage_sentence(metrics: CoverageMetrics) -> str:
    if metrics.applicable_rules == 0 and metrics.evaluated_rules == 0:
        return (
            "Analysis coverage: no rules were evaluated "
            f"({metrics.evaluated_rules} of {metrics.total_general_rules} rules in the rulebook; "
            "applicability assignments missing or planning did not complete)."
        )
    return (
        "Analysis coverage: "
        f"{metrics.pct_applicable_evaluated}% of applicable rules evaluated, "
        f"{metrics.pct_applicable_verified}% independently verified, "
        f"{metrics.pct_substantive_chunks_reviewed}% substantive chunks reviewed."
    )


def partition_verified_findings(state: AnalysisState) -> tuple[list[Finding], list[Finding]]:
    verdicts = {
        fid: vr.verdict for fid, vr in (state.get("verification_results") or {}).items()
    }
    verified: list[Finding] = []
    unresolved: list[Finding] = []
    for rec in (state.get("findings") or {}).values():
        finding = rec.current
        verdict = verdicts.get(finding.finding_id)
        supported = verdict in (Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED)
        citation_ok = not _has_citation_failure(state, finding.finding_id)
        if (
            supported
            and citation_ok
            and finding.status != FindingStatus.UNVERIFIED
        ):
            verified.append(finding)
        elif finding.status in (FindingStatus.AMBIGUOUS, FindingStatus.UNVERIFIED):
            unresolved.append(finding)
        elif verdict in (Verdict.UNSUPPORTED, Verdict.AMBIGUOUS):
            unresolved.append(finding)
    return verified, unresolved


def _has_citation_failure(state: AnalysisState, finding_id: str) -> bool:
    for issue in (state.get("validation_issues") or {}).values():
        if issue.finding_id == finding_id and issue.issue_type.value == "INVALID_CITATION":
            return True
    return False