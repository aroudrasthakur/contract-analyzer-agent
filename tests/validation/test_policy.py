from __future__ import annotations

from decimal import Decimal

from contract_analysis.core.models import CompanyPolicy, FinancialAmount, Severity, SpecialistRole
from contract_analysis.validation.policy import (
    PolicyOutcome,
    compare_values,
    evaluate_structured_requirement,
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


def test_money_currency_mismatch_is_unknown() -> None:
    left = FinancialAmount(value=Decimal("100"), currency="USD")
    right = FinancialAmount(value=Decimal("100"), currency="EUR")
    assert compare_values(left, "eq", right) is None


def test_semantic_requirement_is_unknown_not_finding() -> None:
    ev = evaluate_structured_requirement("Require commercially reasonable security controls", {})
    assert ev.outcome == PolicyOutcome.UNKNOWN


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