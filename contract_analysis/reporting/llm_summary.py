"""Presentation-only executive summary rewrite.

The deterministic report is built first. This module may replace
``executive_summary`` with one model response. Findings and every other
report field stay unchanged. A failed or empty response keeps the
deterministic summary.
"""

from __future__ import annotations

import json
from typing import Any

from contract_analysis.core.models import (
    ContractReport,
    Finding,
    OverallStatus,
    current_semantic_verification,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.reporting.canonical import (
    established_parties,
    finding_citation_validity,
)
from contract_analysis.reporting.risks import aggregate_risks_detailed
from contract_analysis.reporting.sorting import sort_findings
from contract_analysis.reporting.status import determine_run_status
from contract_analysis.validation.coverage import compute_coverage_metrics

SUMMARY_SYSTEM_PROMPT = """You write the executive summary for a completed contract analysis.

Use only the facts in the JSON payload. You may summarize those facts, explain the business implications already supported by the findings, prioritize the listed risks, and state unresolved ambiguities and recorded human decisions.

Do not introduce findings. Do not change severity, classification, or verification. Do not invent evidence, quotes, amounts, parties, or page numbers. Do not replace established legal party names with generic role labels. Do not treat human interpretations as original contract facts. Do not override validation results, human decisions, or the recorded completion status. Write plain prose for a reader who will also see the structured findings. Do not return JSON, a title, or a list of new recommendations.
"""


def build_summary_payload(report: ContractReport, state: ReviewState) -> dict[str, Any]:
    """Compact facts for the summary model. No contract text, rulebook, or conversation."""
    document = state.get("document")
    classification = report.classification
    metrics = compute_coverage_metrics(state)
    risks = aggregate_risks_detailed(state)
    findings = sort_findings(
        [record.current for record in (state.get("findings") or {}).values()]
    )
    results = state.get("verification_results") or {}
    issues = state.get("validation_issues") or {}
    return {
        "document": {
            "filename": report.filename,
            "page_count": document.page_count if document is not None else None,
        },
        "classification": {
            "contract_type": classification.primary_type.value,
            "secondary_types": [item.value for item in classification.secondary_types],
            "confidence": classification.confidence.value,
            "explanation": classification.explanation,
        },
        "parties": established_parties(state),
        "run_status": determine_run_status(state).value,
        "overall_analysis_status": report.overall_analysis_status.value,
        "findings": [
            _finding_payload(finding, results, issues) for finding in findings
        ],
        "risks": {
            "highest_substantiated_commercial_risk": risks.aggregation.overall_level.value,
            "highest_unresolved_material_issue_severity": (
                risks.highest_unresolved_severity.value
            ),
            "counts_by_severity": dict(risks.aggregation.counts_by_severity),
            "counts_by_category": dict(risks.aggregation.counts_by_role),
            "top_finding_ids": list(risks.aggregation.top_finding_ids),
            "overall_level_finding_ids": list(risks.overall_level_finding_ids),
            "unresolved_severity_finding_ids": list(risks.unresolved_severity_finding_ids),
            "supported_risk_ids": list(risks.supported_risk_ids),
            "partially_supported_risk_ids": list(risks.partially_supported_risk_ids),
            "unsupported_claim_ids": list(risks.unsupported_claim_ids),
            "unresolved_ambiguity_ids": list(risks.unresolved_ambiguity_ids),
            "missing_information_ids": list(risks.missing_information_ids),
            "policy_failures": list(risks.policy_failures),
        },
        "coverage": {
            "applicable_rules": metrics.applicable_rules,
            "evaluated_rules": metrics.evaluated_rules,
            "pct_applicable_evaluated": metrics.pct_applicable_evaluated,
            "pct_applicable_verified": metrics.pct_applicable_verified,
            "missing_evaluations": metrics.missing_evaluations,
            "coverage_is_not_contractual_correctness": True,
        },
        "human_decisions": [
            {
                "review_id": decision.review_id,
                "decision_type": decision.decision_type.value,
                "selected_interpretation": decision.selected_interpretation,
                "justification": decision.justification,
            }
            for decision in report.human_decisions
        ],
        "unresolved_finding_ids": [finding.finding_id for finding in report.unresolved_findings],
    }


def summary_payload_json(report: ContractReport, state: ReviewState) -> str:
    return json.dumps(build_summary_payload(report, state), ensure_ascii=False)


async def rewrite_executive_summary(
    report: ContractReport,
    state: ReviewState,
    summary_model: Any | None,
) -> ContractReport:
    """Replace only ``executive_summary``. Any failure keeps the deterministic text."""
    if summary_model is None or not _eligible(report, state):
        return report
    try:
        text = await summary_model.complete(
            system_prompt=SUMMARY_SYSTEM_PROMPT,
            user_payload=summary_payload_json(report, state),
        )
    except Exception:
        return report
    cleaned = (text or "").strip()
    if not cleaned:
        return report
    return report.model_copy(update={"executive_summary": cleaned})


def _eligible(report: ContractReport, state: ReviewState) -> bool:
    if state.get("document") is None:
        return False
    status = report.overall_analysis_status
    return status not in {OverallStatus.FAILED, OverallStatus.PARTIAL}


def _finding_payload(
    finding: Finding,
    verification_results: dict[str, Any] | None = None,
    validation_issues: dict[str, Any] | None = None,
) -> dict[str, Any]:
    verdict = current_semantic_verification(finding, verification_results)
    return {
        "finding_id": finding.finding_id,
        "title": finding.title,
        "status": finding.status.value,
        "severity": finding.severity.value,
        "verification": verdict.value if verdict is not None else None,
        "citation_validity": finding_citation_validity(
            finding, validation_issues
        ).value,
        "interpretation_status": finding.interpretation_status.value,
        "human_resolution": finding.human_resolution.value,
        "affected_parties": list(finding.affected_parties),
        "observation": finding.observation,
        "reasoning": finding.reasoning,
        "consequences": finding.consequences,
        "evidence": [
            {"page_number": evidence.page_number, "exact_quote": evidence.exact_quote}
            for evidence in [
                *finding.evidence,
                *finding.related_evidence,
                *finding.conflicting_evidence,
            ]
        ],
    }
