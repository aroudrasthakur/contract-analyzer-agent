"""Deterministic executive summary construction."""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.models import (
    Finding,
    FindingStatus,
    Severity,
    Verdict,
    current_semantic_verification,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.reporting.canonical import (
    established_parties,
    finding_citation_validity,
    finding_is_unresolved_material,
)
from contract_analysis.reporting.risks import aggregate_risks_detailed
from contract_analysis.reporting.sorting import sort_findings
from contract_analysis.reporting.status import determine_overall_status, determine_run_status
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

    parties = established_parties(state)
    if parties:
        lines.append("Parties: " + ", ".join(parties) + ".")

    try:
        run_status = determine_run_status(state)  # type: ignore[arg-type]
        overall = determine_overall_status(state)  # type: ignore[arg-type]
        lines.append(
            f"Execution status: {run_status.value}. "
            f"Analytical resolution status: {overall.value}."
        )
    except Exception:
        pass

    risks = aggregate_risks_detailed(state)  # type: ignore[arg-type]
    if risks.aggregation.overall_level != Severity.NONE:
        ids = ", ".join(risks.overall_level_finding_ids) or "none"
        lines.append(
            f"Highest substantiated commercial risk: {risks.aggregation.overall_level.value} "
            f"(findings: {ids})."
        )
    else:
        lines.append("Highest substantiated commercial risk: NONE.")
    unresolved_ids = ", ".join(risks.unresolved_severity_finding_ids) or "none"
    lines.append(
        f"Highest unresolved material issue severity: "
        f"{risks.highest_unresolved_severity.value} (findings: {unresolved_ids})."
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

    results = state.get("verification_results") or {}
    issues = state.get("validation_issues") or {}
    for finding in sort_findings(verified)[:5]:
        if finding.status == FindingStatus.RISK_IDENTIFIED:
            verdict = current_semantic_verification(finding, results)
            verdict_text = verdict.value if verdict is not None else "recorded"
            lines.append(
                f"Risk ({finding.severity.value}, {verdict_text}): {finding.title} — {finding.observation}"
            )

    if unresolved:
        lines.append("Unresolved issues requiring attention:")
        for finding in sort_findings(unresolved)[:8]:
            verdict = current_semantic_verification(finding, results)
            citation = finding_citation_validity(finding, issues)
            lines.append(
                f"  - {finding.title}: classification={finding.status.value}; "
                f"severity={finding.severity.value}; "
                f"verification={verdict.value if verdict else 'NOT_REVIEWED'}; "
                f"citation={citation.value}; "
                f"interpretation={finding.interpretation_status.value}; "
                f"human_resolution={finding.human_resolution.value}. "
                f"{finding.reasoning}"
            )

    decisions = list((state.get("human_decisions") or {}).values())
    if decisions:
        lines.append(
            "Human interpretations and decisions (separate from original contractual evidence):"
        )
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


def _review_coverage_sentence(metrics: CoverageMetrics) -> str:
    if metrics.applicable_rules == 0 and metrics.evaluated_rules == 0:
        return (
            "Rule coverage: no rules were evaluated "
            f"({metrics.evaluated_rules} of {metrics.total_general_rules} rules in the rulebook). "
            "Rule coverage records whether rules were evaluated. "
            "It does not measure semantic verification or contractual correctness."
        )
    return (
        "Rule coverage: "
        f"{metrics.pct_applicable_evaluated}% of applicable rules evaluated. "
        "Rule coverage records whether rules were evaluated. "
        "It does not measure semantic verification or contractual correctness. "
        f"Finding verification coverage: {metrics.pct_applicable_verified}% of applicable "
        "rules have supported findings. "
        f"missing evaluations={metrics.missing_evaluations}."
    )


def partition_verified_findings(
    state: ReviewState,
) -> tuple[list[Finding], list[Finding]]:
    results = state.get("verification_results") or {}
    issues = state.get("validation_issues") or {}
    verified: list[Finding] = []
    unresolved: list[Finding] = []
    for rec in (state.get("findings") or {}).values():
        finding = rec.current
        verdict = current_semantic_verification(finding, results)
        citation_ok = finding_citation_validity(finding, issues).value != "NOT_FOUND"
        if (
            verdict == Verdict.SUPPORTED
            and citation_ok
            and finding.status != FindingStatus.UNVERIFIED
        ):
            verified.append(finding)
        if (
            finding_is_unresolved_material(finding)
            or verdict in (Verdict.PARTIALLY_SUPPORTED, Verdict.UNSUPPORTED, Verdict.AMBIGUOUS)
            or not citation_ok
        ):
            unresolved.append(finding)
    return verified, unresolved
