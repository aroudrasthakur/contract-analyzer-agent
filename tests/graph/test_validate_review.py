"""Deterministic validation routing and calculation matching."""

from __future__ import annotations

from contract_analysis.core.models import (
    CalculationRecord,
    FindingRecord,
    FindingStatus,
    IssueType,
    Severity,
    Verdict,
    VerificationResult,
)
from contract_analysis.graph.nodes import (
    _calculation_issues,
    _choose_validate_route,
    _verification_issues,
    calculation_results_match,
)
from contract_analysis.graph.routing import route_after_validate
from tests.core.conftest import make_finding


def test_calculation_results_match_numeric_equivalents() -> None:
    assert calculation_results_match("12000", "12000.00")
    assert calculation_results_match("12000.00", "12000")
    assert calculation_results_match(" 8500 ", "8500.00")
    assert not calculation_results_match("12000", "12000.01")
    assert calculation_results_match("2026-01-15", "2026-01-15")
    assert not calculation_results_match("2026-01-15", "2026-01-16")


def test_recorded_calculation_accepts_equivalent_decimal_result() -> None:
    finding = make_finding(
        "F-001",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    ).model_copy(
        update={
            "calculation_records": [
                CalculationRecord(
                    operation="subtract",
                    input_values={"a": "216000", "b": "204000"},
                    result="12000",
                )
            ]
        }
    )
    assert _calculation_issues([finding]) == []


def test_recorded_calculation_still_rejects_a_real_mismatch() -> None:
    finding = make_finding(
        "F-001",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    ).model_copy(
        update={
            "calculation_records": [
                CalculationRecord(
                    operation="subtract",
                    input_values={"a": "216000", "b": "204000"},
                    result="11999",
                )
            ]
        }
    )
    issues = _calculation_issues([finding])
    assert len(issues) == 1
    assert "12000.00" in issues[0].explanation


def _route_state(**ctx) -> dict:
    return {
        "observability_context": ctx,
        "validation_issues": {},
        "human_review_items": {},
        "human_decisions": {},
        "run_status": None,
    }


def test_unnamed_investigation_goes_to_human_review_when_judgment_is_needed() -> None:
    state = _route_state(
        needs_additional_investigation=True,
        needs_human_judgment=True,
        review_complete=False,
        investigation_finding_ids=[],
        coverage_gaps=[],
    )
    assert _choose_validate_route(state, []) == "prepare_human_review"
    assert route_after_validate(state) == "prepare_human_review"


def test_unnamed_investigation_finishes_when_nothing_specific_remains() -> None:
    state = _route_state(
        needs_additional_investigation=True,
        needs_human_judgment=False,
        review_complete=False,
        investigation_finding_ids=[],
        coverage_gaps=[],
    )
    assert _choose_validate_route(state, []) == "generate_report"
    assert route_after_validate(state) == "generate_report"


def test_named_investigation_still_returns_to_the_review_agent() -> None:
    state = _route_state(
        needs_additional_investigation=True,
        needs_human_judgment=True,
        review_complete=False,
        investigation_finding_ids=["finding_liability_cap"],
        coverage_gaps=[],
    )
    assert _choose_validate_route(state, []) == "review_agent"
    assert route_after_validate(state) == "review_agent"


def test_ambiguous_finding_with_partial_verification_goes_to_human_review() -> None:
    finding = make_finding(
        "F-3",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.MEDIUM,
        with_evidence=True,
    ).model_copy(update={"verification_status": Verdict.PARTIALLY_SUPPORTED, "rule_id": "RSK-03"})
    state = {
        "findings": {
            "F-3": FindingRecord(finding_id="F-3", current_revision=1, current=finding),
        },
        "verification_results": {
            "F-3": VerificationResult(
                finding_id="F-3",
                verdict=Verdict.PARTIALLY_SUPPORTED,
                explanation="The contract does not resolve the timing relationship.",
            )
        },
        "observability_context": {
            "needs_human_judgment": True,
            "review_complete": False,
        },
        "validation_issues": {},
        "human_review_items": {},
        "human_decisions": {},
    }
    issues = _verification_issues(state)
    assert len(issues) == 1
    assert issues[0].issue_type == IssueType.UNSUPPORTED_CONCLUSION
    assert issues[0].requires_human_review is False
    assert _choose_validate_route(state, issues) == "prepare_human_review"


def test_partially_supported_risk_finding_still_returns_to_the_review_agent() -> None:
    finding = make_finding(
        "F-1",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        with_evidence=True,
    ).model_copy(update={"verification_status": Verdict.PARTIALLY_SUPPORTED})
    state = {
        "findings": {
            "F-1": FindingRecord(finding_id="F-1", current_revision=1, current=finding),
        },
        "verification_results": {
            "F-1": VerificationResult(
                finding_id="F-1",
                verdict=Verdict.PARTIALLY_SUPPORTED,
                explanation="Exceptions were not assessed.",
            )
        },
        "observability_context": {},
        "validation_issues": {},
        "human_review_items": {},
        "human_decisions": {},
    }
    issues = _verification_issues(state)
    assert len(issues) == 1
    assert issues[0].issue_type == IssueType.UNSUPPORTED_CONCLUSION
    assert issues[0].requires_human_review is False
    assert _choose_validate_route(state, issues) == "review_agent"


def test_coverage_gaps_still_return_to_the_review_agent() -> None:
    state = _route_state(
        needs_additional_investigation=False,
        needs_human_judgment=False,
        review_complete=False,
        investigation_finding_ids=[],
        coverage_gaps=["CMP-05"],
    )
    assert _choose_validate_route(state, []) == "review_agent"
    assert route_after_validate(state) == "review_agent"
