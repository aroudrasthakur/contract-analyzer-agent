"""Inline fictional ReviewState fixtures for human-review tests."""

from __future__ import annotations

from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractType,
    Finding,
    FindingStatus,
    Materiality,
    RuleAssignment,
    Severity,
    SpecialistRole,
    Verdict,
)
from contract_analysis.core.state import initial_review_state
from tests.validation.conftest import (
    make_pages_document,
    page_evidence,
    record_for,
    sample_rule,
)

PAGE_1 = (
    "Section 4.1 Either party may terminate this Agreement upon thirty (30) days "
    "written notice to the other party."
)
PAGE_2 = (
    "Section 6.3 The Provider shall maintain commercially reasonable insurance "
    "during the term."
)
PAGE_3 = (
    "Section 9.2 Either party may terminate this Agreement upon ninety (90) days "
    "written notice for the same termination event. Schedule B is not attached."
)


def termination_document():
    return make_pages_document([PAGE_1, PAGE_2, PAGE_3], filename="fictional-notice.pdf")


def review_finding(
    finding_id: str,
    *,
    document,
    quote: str,
    page_number: int,
    section_id: str,
    rule_id: str = "LIF-01",
    status: FindingStatus = FindingStatus.AMBIGUOUS,
    severity: Severity = Severity.HIGH,
    title: str = "Termination notice period",
    observation: str = "Notice period language requires interpretation.",
    reasoning: str = "The cited clause states a notice period.",
    alternatives: list[str] | None = None,
    conflicting=None,
    parties: list[str] | None = None,
    missing: list[str] | None = None,
    consequences: str = "",
    verification: Verdict | None = None,
    materiality: Materiality = Materiality.MATERIAL,
) -> Finding:
    evidence = [
        page_evidence(document, quote, page_number=page_number, section_id=section_id)
    ]
    if status == FindingStatus.RISK_IDENTIFIED and severity == Severity.NONE:
        severity = Severity.MEDIUM
    return Finding(
        finding_id=finding_id,
        task_id="review",
        agent_role=None,
        rule_id=rule_id,
        title=title,
        observation=observation,
        status=status,
        severity=severity,
        reasoning=reasoning,
        evidence=evidence,
        alternative_interpretations=alternatives or [],
        conflicting_evidence=list(conflicting or []),
        affected_parties=parties or ["Provider", "Customer"],
        missing_information=missing or [],
        consequences=consequences,
        confidence=Confidence.MEDIUM,
        verification_status=verification,
        recommended_action="",
        materiality=materiality,
        materiality_justification=(
            "The issue can change a material contractual outcome."
            if materiality == Materiality.MATERIAL
            else "The wording is general and the practical consequence is minor."
        ),
    )


def contradictory_termination_state():
    document = termination_document()
    quote_30 = "thirty (30) days written notice"
    quote_90 = "ninety (90) days written notice"
    ev_90 = page_evidence(
        document, quote_90, page_number=3, section_id="9.2"
    )
    finding_a = review_finding(
        "f_notice_30",
        document=document,
        quote=quote_30,
        page_number=1,
        section_id="4.1",
        alternatives=[
            "The 30-day notice in Section 4.1 controls termination.",
            "The 90-day notice in Section 9.2 controls termination.",
        ],
        conflicting=[ev_90],
        consequences=(
            "A 30-day period shortens the wind-down window; a 90-day period extends it."
        ),
        missing=["An amendment or order-of-precedence instruction for termination notice."],
    )
    finding_b = review_finding(
        "f_notice_90",
        document=document,
        quote=quote_90,
        page_number=3,
        section_id="9.2",
        alternatives=[
            "The 90-day notice in Section 9.2 controls termination.",
            "The 30-day notice in Section 4.1 controls termination.",
        ],
        conflicting=[
            page_evidence(document, quote_30, page_number=1, section_id="4.1")
        ],
        consequences=(
            "Applying 90 days delays exit; applying 30 days accelerates exit."
        ),
        missing=["An amendment or order-of-precedence instruction for termination notice."],
    )
    rules = [
        sample_rule("LIF-01"),
        sample_rule("GEN-01"),
        sample_rule("CMP-01"),
    ]
    state = initial_review_state(document, review_rules=rules, analysis_id="review-notice")
    state["classification"] = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Fictional services agreement covering termination notice.",
        evidence=[],
    )
    state["rule_applicability"] = {
        rule.rule_id: RuleAssignment(
            rule_id=rule.rule_id,
            applicable=True,
            applicability_reason="Mandatory or termination-related rule.",
        )
        for rule in rules
    }
    state["findings"] = {
        "f_notice_30": record_for(finding_a),
        "f_notice_90": record_for(finding_b),
    }
    return state, finding_a, finding_b


def supported_risk_state():
    document = termination_document()
    finding = review_finding(
        "f_risk",
        document=document,
        quote="commercially reasonable insurance",
        page_number=2,
        section_id="6.3",
        rule_id="RSK-01",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        title="Insurance obligation is qualitative",
        observation="Insurance must be commercially reasonable.",
        reasoning="The clause uses an open-ended insurance standard.",
        verification=Verdict.SUPPORTED,
        consequences="Coverage disputes may arise if the standard is contested.",
    )
    state = initial_review_state(
        document, review_rules=[sample_rule("RSK-01")], analysis_id="review-risk"
    )
    state["classification"] = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Fictional services agreement.",
        evidence=[],
    )
    state["rule_applicability"] = {
        "RSK-01": RuleAssignment(
            rule_id="RSK-01",
            applicable=True,
            applicability_reason="Risk clause present.",
        )
    }
    state["findings"] = {"f_risk": record_for(finding)}
    return state, finding


def unrelated_issues_state():
    state, finding_a, finding_b = contradictory_termination_state()
    document = state["document"]
    missing = review_finding(
        "f_schedule",
        document=document,
        quote="Schedule B is not attached.",
        page_number=3,
        section_id="9.2",
        rule_id="CMP-01",
        status=FindingStatus.MISSING,
        severity=Severity.LOW,
        title="Schedule B is missing",
        observation="The contract refers to Schedule B, which is not attached.",
        reasoning="The page states that Schedule B is not attached.",
        missing=["A copy of Schedule B."],
        consequences="Pricing or service levels in Schedule B cannot be reviewed.",
        alternatives=[],
    )
    state["findings"]["f_schedule"] = record_for(missing)
    return state, finding_a, finding_b, missing
