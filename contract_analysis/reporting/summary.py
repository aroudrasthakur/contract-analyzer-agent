"""Deterministic executive summary construction."""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.models import Finding, FindingStatus, Severity, Verdict
from contract_analysis.core.state import ReviewState
from contract_analysis.reporting.risks import aggregate_risks_detailed
from contract_analysis.reporting.sorting import sort_findings
from contract_analysis.validation.metrics import CoverageMetrics
from contract_analysis.validation.policy import evaluate_company_policies


def build_executive_summary(
    state: ReviewState,
    *,
    metrics: CoverageMetrics,
    verified: list[Finding],
    unresolved: list[Finding],
) -> str:
    return _review_executive_summary(
        state, metrics=metrics, verified=verified, unresolved=unresolved
    )


def _review_executive_summary(
    state: Mapping[str, Any],
    *,
    metrics: CoverageMetrics,
    verified: list[Finding],
    unresolved: list[Finding],
) -> str:
    classification = state.get("classification")
    lines: list[str] = []
    document = state.get("document")
    if document is not None:
        lines.append(
            f"Contract: {document.filename} ({document.page_count} page(s))."
        )

    if classification:
        lines.append(
            f"Contract type: {classification.primary_type.value} "
            f"(confidence: {classification.confidence.value})."
        )
        if classification.explanation:
            lines.append(classification.explanation)
    else:
        lines.append("Contract type: UNKNOWN (classification unavailable).")

    parties = _parties_from_findings(state)
    if parties:
        lines.append("Parties: " + ", ".join(parties) + ".")

    risks = aggregate_risks_detailed(state)  # type: ignore[arg-type]
    if risks.aggregation.overall_level != Severity.NONE:
        ids = ", ".join(risks.overall_level_finding_ids) or "none"
        lines.append(
            f"Highest substantiated risk level: {risks.aggregation.overall_level.value} "
            f"(findings: {ids})."
        )
    if risks.supported_risk_ids:
        lines.append(
            "Fully supported risks: " + ", ".join(risks.supported_risk_ids) + "."
        )
    if risks.partially_supported_risk_ids:
        lines.append(
            "Partially supported potential risks (not fully verified): "
            + ", ".join(risks.partially_supported_risk_ids)
            + "."
        )
    if risks.unsupported_claim_ids:
        lines.append(
            "Unsupported or unverified claims: "
            + ", ".join(risks.unsupported_claim_ids)
            + "."
        )

    for finding in sort_findings(verified)[:5]:
        if finding.status == FindingStatus.RISK_IDENTIFIED:
            verdict = finding.verification_status.value if finding.verification_status else "recorded"
            lines.append(
                f"Risk ({finding.severity.value}, {verdict}): {finding.title} — {finding.observation}"
            )

    if unresolved:
        lines.append("Unresolved issues requiring attention:")
        for finding in sort_findings(unresolved)[:8]:
            lines.append(f"  - {finding.title}: {finding.reasoning}")

    decisions = list((state.get("human_decisions") or {}).values())
    if decisions:
        lines.append("Human interpretations and decisions:")
        for decision in sorted(decisions, key=lambda d: d.review_id):
            selected = decision.selected_interpretation or "(none)"
            lines.append(
                f"  - {decision.review_id}: {decision.decision_type.value}; "
                f"interpretation={selected}; {decision.justification}"
            )

    policies = evaluate_company_policies(state)  # type: ignore[arg-type]
    if policies:
        lines.append("Company policy evaluation (separate from contractual findings):")
        for outcome in policies:
            lines.append(
                f"  - {outcome.policy_id}: {outcome.outcome.value} — {outcome.explanation}"
            )

    metrics_obj = state.get("execution_metrics")
    if metrics_obj is not None:
        lines.append(
            "Execution metrics: "
            f"llm_calls={metrics_obj.llm_calls}, "
            f"tool_calls={metrics_obj.tool_calls}, "
            f"tokens={metrics_obj.input_tokens}/{metrics_obj.output_tokens}, "
            f"review_iterations={metrics_obj.review_iterations}, "
            f"validation_passes={metrics_obj.validation_passes}, "
            f"active_seconds={metrics_obj.active_seconds}, "
            f"recursion_limit={metrics_obj.recursion_limit}."
        )

    lines.append(_review_coverage_sentence(metrics))
    return "\n".join(lines)


def _parties_from_findings(state: Mapping[str, Any]) -> list[str]:
    parties: list[str] = []
    for record in (state.get("findings") or {}).values():
        for party in record.current.affected_parties:
            if party not in parties:
                parties.append(party)
    classification = state.get("classification")
    if classification and classification.explanation:
        pass
    return parties


def _review_coverage_sentence(metrics: CoverageMetrics) -> str:
    if metrics.applicable_rules == 0 and metrics.evaluated_rules == 0:
        return (
            "Review coverage: no rules were evaluated "
            f"({metrics.evaluated_rules} of {metrics.total_general_rules} rules in the rulebook)."
        )
    return (
        "Review coverage: "
        f"{metrics.pct_applicable_evaluated}% of applicable rules evaluated, "
        f"{metrics.pct_applicable_verified}% verified, "
        f"missing evaluations={metrics.missing_evaluations}."
    )


def partition_verified_findings(
    state: ReviewState,
) -> tuple[list[Finding], list[Finding]]:
    verdicts = {
        fid: vr.verdict for fid, vr in (state.get("verification_results") or {}).items()
    }
    verified: list[Finding] = []
    unresolved: list[Finding] = []
    for rec in (state.get("findings") or {}).values():
        finding = rec.current
        verdict = verdicts.get(finding.finding_id)
        if verdict is None:
            verdict = finding.verification_status
        supported = verdict == Verdict.SUPPORTED
        partial = verdict == Verdict.PARTIALLY_SUPPORTED
        citation_ok = not _has_citation_failure(state, finding.finding_id)
        if supported and citation_ok and finding.status != FindingStatus.UNVERIFIED:
            verified.append(finding)
        elif (
            finding.status in (FindingStatus.AMBIGUOUS, FindingStatus.UNVERIFIED)
            or partial
            or verdict in (Verdict.UNSUPPORTED, Verdict.AMBIGUOUS)
            or not citation_ok
        ):
            unresolved.append(finding)
    return verified, unresolved


def _has_citation_failure(state: Mapping[str, Any], finding_id: str) -> bool:
    for issue in (state.get("validation_issues") or {}).values():
        if issue.finding_id == finding_id and issue.issue_type.value == "INVALID_CITATION":
            return True
    return False
