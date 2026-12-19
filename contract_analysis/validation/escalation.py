"""Central human-escalation policy. Shared by CLI, API, and the graph."""

from __future__ import annotations

from contract_analysis.core.models import (
    EscalationDecision,
    Finding,
    FindingStatus,
    HumanResolutionStatus,
    Materiality,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.core.ids import stable_id

GENERIC_INVESTIGATION = (
    "review the contract again",
    "increase confidence",
    "look for additional risks",
    "recheck everything",
)


def _finding_list(state: ReviewState) -> list[Finding]:
    return [record.current for record in (state.get("findings") or {}).values() if not record.current.retracted]


def criterion_review_id(state: ReviewState, criterion_id: str) -> str:
    return stable_id("review", state["document"].document_id if state.get("document") else "", "criterion", criterion_id)


def policy_review_id(state: ReviewState, policy_id: str) -> str:
    return stable_id("review", state["document"].document_id if state.get("document") else "", "policy", policy_id)


def evaluate_escalation(state: ReviewState) -> EscalationDecision:
    """Return whether validated analytical results require human review."""
    findings = _finding_list(state)
    assessments = list((state.get("criterion_assessments") or {}).values())
    policies = state.get("company_policies") or []
    reasons: list[str] = []
    finding_ids: list[str] = []
    criterion_ids: list[str] = []
    policy_ids: list[str] = []
    information: list[str] = []
    evidence_ids: list[str] = []
    materiality_basis = ""

    decided = {
        decision.review_id
        for decision in (state.get("human_decisions") or {}).values()
    }

    for finding in findings:
        if finding.human_resolution in {
            HumanResolutionStatus.ACCEPTED,
            HumanResolutionStatus.PROVIDED,
            HumanResolutionStatus.UNRESOLVED,
        }:
            continue
        verdict = finding.verification_status
        stored = (state.get("verification_results") or {}).get(finding.finding_id)
        if stored is not None:
            verdict = stored.verdict
        # Never ask a human to authorize an unsupported model assertion.
        # Grounded UNVERIFIED findings may ask for genuinely external material
        # information, but cannot be promoted to established conclusions.
        if verdict is not None and verdict.value == "UNSUPPORTED" and not (
            finding.status == FindingStatus.UNVERIFIED and finding.evidence and finding.missing_information
        ):
            continue
        material = finding.materiality == Materiality.MATERIAL
        unknown_materiality = finding.materiality == Materiality.UNKNOWN
        minor = finding.severity.value in {"NONE", "LOW"} and finding.materiality == Materiality.NON_MATERIAL
        if finding.status == FindingStatus.AMBIGUOUS and (material or unknown_materiality) and not minor:
            if len(finding.alternative_interpretations) >= 2 or finding.missing_information or finding.conflicting_evidence:
                reasons.append("MATERIAL_UNRESOLVED_AMBIGUITY")
                finding_ids.append(finding.finding_id)
                criterion_ids.extend(finding.related_criterion_ids)
                information.append(
                    finding.recommended_action
                    or "Which interpretation is intended, or what additional information is required?"
                )
                materiality_basis = finding.materiality_justification or finding.materiality.value
        if finding.conflicting_evidence and (material or unknown_materiality):
            reasons.append("MATERIAL_UNRESOLVED_CONTRADICTION")
            finding_ids.append(finding.finding_id)
            information.append(
                "Which provision controls this category of obligations, or is additional information required?"
            )
        if finding.status == FindingStatus.MISSING and finding.missing_information and (material or unknown_materiality):
            reasons.append("MISSING_EXTERNAL_INFORMATION")
            finding_ids.append(finding.finding_id)
            information.extend(finding.missing_information)

    for assessment in assessments:
        if (assessment.applicability.value == "UNKNOWN" and assessment.materiality == Materiality.MATERIAL
                and criterion_review_id(state, assessment.criterion_id) not in decided):
            reasons.append("UNRESOLVED_MATERIAL_APPLICABILITY")
            criterion_ids.append(assessment.criterion_id)
            information.append(
                f"What business context determines whether {assessment.criterion_id} applies?"
            )

    for policy in policies:
        guidance = (policy.applicability_guidance or "").lower()
        if ("human approval" in guidance or "requires approval" in guidance) and policy_review_id(state, policy.policy_id) not in decided:
            reasons.append("EXPLICIT_COMPANY_APPROVAL")
            policy_ids.append(policy.policy_id)
            information.append(f"Company policy {policy.policy_id} requires human approval.")

    repair_exhausted = int(state.get("targeted_rounds") or 0) >= 2
    incomplete = [
        entry.criterion_id
        for entry in (state.get("criterion_coverage") or {}).values()
        if entry.coverage_state.value in {"NOT_EXAMINED", "VALIDATION_FAILED", "UNVERIFIED"}
    ]
    if repair_exhausted and incomplete:
        answerable = [
            finding
            for finding in findings
            if finding.materiality in {Materiality.MATERIAL, Materiality.UNKNOWN}
            and (finding.verification_status is None or finding.verification_status.value != "UNSUPPORTED")
            and bool(finding.evidence or finding.conflicting_evidence)
            and finding.human_resolution not in {HumanResolutionStatus.ACCEPTED, HumanResolutionStatus.PROVIDED, HumanResolutionStatus.UNRESOLVED}
            and (finding.missing_information or finding.alternative_interpretations)
        ]
        if answerable:
            reasons.append("MATERIAL_DEFICIENCY_AFTER_REPAIR")
            finding_ids.extend(item.finding_id for item in answerable)
            information.append("Please supply the missing information needed to complete the assessment.")

    # HIGH/CRITICAL severity alone is not an escalation reason.
    unique_reasons = list(dict.fromkeys(reasons))
    required = bool(unique_reasons) and bool(finding_ids or criterion_ids or policy_ids)
    if unique_reasons and not information:
        required = False
        unique_reasons.append("VALIDATION_DEFICIENCY_NO_ANSWERABLE_QUESTION")
    return EscalationDecision(
        required=required and bool(unique_reasons) and "VALIDATION_DEFICIENCY_NO_ANSWERABLE_QUESTION" not in unique_reasons,
        reason_codes=unique_reasons,
        related_finding_ids=sorted(set(finding_ids)),
        related_criterion_ids=sorted(set(criterion_ids)),
        related_policy_ids=sorted(set(policy_ids)),
        information_required=list(dict.fromkeys(information)),
        evidence_ids=evidence_ids,
        materiality_basis=materiality_basis,
    )


def investigation_is_authorized(request: object) -> tuple[bool, str]:
    question = str(getattr(request, "unresolved_question", "") or "").strip().lower()
    reason = str(getattr(request, "reason", "") or "").strip().lower()
    source = str(getattr(getattr(request, "expected_source", None), "value", getattr(request, "expected_source", "")) or "")
    blob = f"{question} {reason}"
    if not question or not reason:
        return False, "INVESTIGATION_INCOMPLETE"
    if any(phrase in blob for phrase in GENERIC_INVESTIGATION):
        return False, "GENERIC_INVESTIGATION_REJECTED"
    if source in {"HUMAN", "UNAVAILABLE"}:
        return False, "INVESTIGATION_REQUIRES_HUMAN_OR_UNAVAILABLE"
    if source not in {"CONTRACT", "AVAILABLE_TOOL", "COMPANY_POLICY"}:
        return False, "INVESTIGATION_SOURCE_INVALID"
    related = list(getattr(request, "related_criterion_ids", []) or []) + list(
        getattr(request, "related_finding_references", []) or []
    )
    if not related:
        return False, "INVESTIGATION_MISSING_TARGETS"
    return True, "INVESTIGATION_AUTHORIZED"
