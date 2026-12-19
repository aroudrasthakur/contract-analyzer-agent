from __future__ import annotations

from decimal import Decimal

from contract_analysis.core.models import (
    CompanyPolicy,
    Evidence,
    FinancialAmount,
    Finding,
    FindingStatus,
    Severity,
    SpecialistRole,
    Verdict,
    VerificationResult,
)
from contract_analysis.validation.policy import (
    PolicyOutcome,
    compare_values,
    evaluate_company_policy,
    evaluate_structured_requirement,
    semantic_policy_outcome_from_findings,
)

DOC_ID = "a" * 64


def _evidence(quote: str = "Net 45 payment terms apply.") -> Evidence:
    return Evidence(
        document_id=DOC_ID,
        page_number=1,
        exact_quote=quote,
        start_offset=0,
        end_offset=len(quote),
    )


def _finding(
    *,
    finding_id: str,
    rule_id: str,
    status: FindingStatus,
    observation: str,
    reasoning: str,
    company_policy_ids: list[str] | None = None,
) -> Finding:
    severity = Severity.MEDIUM if status == FindingStatus.RISK_IDENTIFIED else Severity.NONE
    return Finding(
        finding_id=finding_id,
        rule_id=rule_id,
        title="Fictional policy finding",
        observation=observation,
        status=status,
        severity=severity,
        reasoning=reasoning,
        evidence=[_evidence()] if status == FindingStatus.RISK_IDENTIFIED else [_evidence()],
        company_policy_ids=company_policy_ids or [],
    )


def test_policy_pass_fail_and_unknown() -> None:
    facts = {"payment_term_days": 30, "annual_fee": FinancialAmount(value=Decimal("12000"))}
    pass_req = evaluate_structured_requirement(
        "POLICY_CHECK:payment_term_days|lte|45", facts
    )
    fail_req = evaluate_structured_requirement(
        "POLICY_CHECK:annual_fee|lt|$10000", facts
    )
    unknown_req = evaluate_structured_requirement(
        "POLICY_CHECK:missing_field|eq|yes", facts
    )
    assert pass_req.outcome == PolicyOutcome.PASS
    assert fail_req.outcome == PolicyOutcome.FAIL
    assert unknown_req.outcome == PolicyOutcome.UNKNOWN
    assert pass_req.requirement.startswith("POLICY_CHECK:")
    assert pass_req.reasoning
    assert fail_req.evidence_summary


def test_money_currency_mismatch_is_unknown() -> None:
    left = FinancialAmount(value=Decimal("100"), currency="USD")
    right = FinancialAmount(value=Decimal("100"), currency="EUR")
    assert compare_values(left, "eq", right) is None


def test_semantic_requirement_is_unknown_not_finding() -> None:
    ev = evaluate_structured_requirement("Require commercially reasonable security controls", {})
    assert ev.outcome == PolicyOutcome.UNKNOWN
    assert ev.requirement.startswith("Require commercially")
    assert ev.reasoning


def test_company_policy_model_for_state_tests() -> None:
    policy = CompanyPolicy(
        policy_id="POL-01",
        name="Payment cap",
        category="Financial",
        assigned_agent=SpecialistRole.FINANCIAL,
        requirements=["POLICY_CHECK:payment_term_days|lte|30"],
        applicability_guidance="Applies to services contracts",
        severity_if_unmet=Severity.HIGH,
    )
    assert policy.policy_id == "POL-01"


def test_not_applicable_policy_outcome_cites_requirement_and_reason() -> None:
    policy = CompanyPolicy(
        policy_id="POL-SEC",
        name="Security schedule",
        category="information security",
        assigned_agent=SpecialistRole.COMPLETENESS,
        requirements=["Supplier must attach a security schedule"],
        applicability_guidance="Applies only when the fictional contract processes customer data.",
        severity_if_unmet=Severity.MEDIUM,
    )
    outcomes = evaluate_company_policy(policy, {}, applicable=False)
    assert len(outcomes) == 1
    assert outcomes[0].outcome == PolicyOutcome.NOT_APPLICABLE
    assert outcomes[0].requirement
    assert outcomes[0].reasoning
    assert "customer data" in outcomes[0].explanation


def test_ambiguous_provision_yields_unknown_policy_result() -> None:
    policy = CompanyPolicy(
        policy_id="POL-NOTICE",
        name="Termination notice",
        category="termination rights",
        assigned_agent=SpecialistRole.COMPLETENESS,
        requirements=["Either party may terminate on 30 days notice"],
        applicability_guidance="Applies to services contracts",
        severity_if_unmet=Severity.MEDIUM,
    )
    finding = _finding(
        finding_id="f-amb",
        rule_id="POL-NOTICE",
        status=FindingStatus.AMBIGUOUS,
        observation="Notice period can be read as 30 or 60 days.",
        reasoning="Two clauses state different notice periods for the same event.",
        company_policy_ids=["POL-NOTICE"],
    )
    result = semantic_policy_outcome_from_findings(policy, [finding], {})
    assert result.outcome == PolicyOutcome.UNKNOWN
    assert result.requirement
    assert "ambiguous" in result.explanation.lower() or "ambiguous" in result.reasoning.lower()


def test_clear_provision_can_still_fail_company_policy() -> None:
    policy = CompanyPolicy(
        policy_id="POL-CAP",
        name="Minimum liability cap",
        category="liability caps",
        assigned_agent=SpecialistRole.COMPLETENESS,
        requirements=["Liability cap must be at least 500000 USD"],
        applicability_guidance="Applies to services contracts",
        severity_if_unmet=Severity.HIGH,
    )
    finding = _finding(
        finding_id="f-clear",
        rule_id="RSK-01",
        status=FindingStatus.CLEAR,
        observation="The cap is clearly stated as 100000 USD and violates policy POL-CAP.",
        reasoning="The understood cap does not meet the supplied company threshold.",
        company_policy_ids=["POL-CAP"],
    )
    verification = {
        "f-clear": VerificationResult(
            finding_id="f-clear",
            verdict=Verdict.SUPPORTED,
            explanation="Quote matches the fictional cap clause.",
        )
    }
    result = semantic_policy_outcome_from_findings(policy, [finding], verification)
    assert result.outcome == PolicyOutcome.FAIL
    assert result.evidence_quotes
    assert result.requirement
    assert result.reasoning


def test_verified_clear_policy_finding_can_pass() -> None:
    policy = CompanyPolicy(
        policy_id="POL-OK",
        name="Written notice",
        category="termination rights",
        assigned_agent=SpecialistRole.COMPLETENESS,
        requirements=["Termination notice must be in writing"],
        applicability_guidance="Applies to services contracts",
        severity_if_unmet=Severity.LOW,
    )
    finding = _finding(
        finding_id="f-pass",
        rule_id="POL-OK",
        status=FindingStatus.CLEAR,
        observation="Written notice is required.",
        reasoning="The fictional clause requires written notice.",
    )
    verification = {
        "f-pass": VerificationResult(
            finding_id="f-pass",
            verdict=Verdict.SUPPORTED,
            explanation="Supported by the fictional notice clause.",
        )
    }
    result = semantic_policy_outcome_from_findings(policy, [finding], verification)
    assert result.outcome == PolicyOutcome.PASS
    assert result.requirement
    assert result.reasoning
