"""Phase 4 deterministic integrity validation regressions."""

from __future__ import annotations

from datetime import datetime, timezone

from contract_analysis.core.models import (
    CalculationRecord,
    DecisionType,
    FindingStatus,
    HumanDecision,
    HumanResolutionStatus,
    IssueType,
    RuleAssignment,
    RuleOutcome,
    Severity,
    ToolResult,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.state import initial_review_state
from contract_analysis.graph.nodes import _choose_validate_route, _verification_issues
from contract_analysis.human_review.prepare import pending_review_items, prepare_review_items
from contract_analysis.validation.integrity import (
    calculation_issues,
    synchronize_verification_mirrors,
    validate_review_integrity,
)
from tests.core.conftest import make_finding
from tests.human_review.review_fixtures import (
    contradictory_termination_state,
    review_finding,
    supported_risk_state,
)
from tests.validation.conftest import (
    make_document,
    page_evidence,
    record_for,
    review_state,
    sample_rule,
)


def _finding(finding_id: str, **updates):
    status = updates.pop("status", FindingStatus.CLEAR)
    severity = updates.pop("severity", Severity.NONE)
    finding = make_finding(
        finding_id,
        status=status,
        severity=severity,
        with_evidence=True,
    )
    payload = {"rule_id": "FIN-01", "rule_ids": ["FIN-01"], **updates}
    return finding.model_copy(update=payload)


def _complete_rule_state(**overrides):
    rule = sample_rule("FIN-01")
    state = review_state(review_rules=[rule])
    state["rule_applicability"] = {
        "FIN-01": RuleAssignment(
            rule_id="FIN-01",
            applicable=True,
            applicability_reason="Payment clause present.",
        )
    }
    state["rule_outcomes"] = {
        "FIN-01": RuleOutcome(
            rule_id="FIN-01",
            classification=FindingStatus.CLEAR,
            finding_ids=[],
        )
    }
    state.update(overrides)
    return state


def test_risk_identified_with_alternative_explanations_is_not_reclassified() -> None:
    finding = _finding(
        "f_risk_alts",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        alternative_interpretations=[
            "The fee is a monthly charge.",
            "The fee could be read as an annual charge.",
        ],
        verification_status=Verdict.SUPPORTED,
    )
    state = _complete_rule_state(
        findings={"f_risk_alts": record_for(finding)},
        verification_results={
            "f_risk_alts": VerificationResult(
                finding_id="f_risk_alts",
                verdict=Verdict.SUPPORTED,
                explanation="The quoted payment language supports the identified risk.",
            )
        },
    )
    issues = validate_review_integrity(state)
    assert not any("AMBIGUOUS" in issue.explanation for issue in issues)
    assert finding.status == FindingStatus.RISK_IDENTIFIED
    assert prepare_review_items(state) == []


def test_missing_finding_with_clarification_question_keeps_classification() -> None:
    document = make_document(page_text="Schedule B is not attached to this Agreement.")
    finding = _finding(
        "f_missing_schedule",
        status=FindingStatus.MISSING,
        severity=Severity.LOW,
        evidence=[page_evidence(document, "Schedule B is not attached")],
        missing_information=["Can you supply the missing Schedule B?"],
        verification_status=Verdict.SUPPORTED,
    )
    state = _complete_rule_state(
        document=document,
        findings={"f_missing_schedule": record_for(finding)},
        verification_results={
            "f_missing_schedule": VerificationResult(
                finding_id="f_missing_schedule",
                verdict=Verdict.SUPPORTED,
                explanation="The page states that Schedule B is not attached.",
            )
        },
    )
    issues = validate_review_integrity(state)
    assert finding.status == FindingStatus.MISSING
    assert not any(issue.issue_type == IssueType.AMBIGUITY for issue in issues)
    items = prepare_review_items(state)
    assert items
    assert "f_missing_schedule" in items[0].related_finding_ids


def test_supported_ambiguity_does_not_require_ambiguous_verdict() -> None:
    finding = _finding(
        "f_supported_amb",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.MEDIUM,
        verification_status=Verdict.AMBIGUOUS,
        human_resolution=HumanResolutionStatus.NOT_REQUIRED,
    )
    stored = VerificationResult(
        finding_id="f_supported_amb",
        verdict=Verdict.SUPPORTED,
        explanation="The quoted language supports that competing readings remain open.",
    )
    synced = synchronize_verification_mirrors(
        {"f_supported_amb": record_for(finding)},
        {"f_supported_amb": stored},
    )
    assert synced["f_supported_amb"].current.verification_status == Verdict.SUPPORTED
    assert synced["f_supported_amb"].current.status == FindingStatus.AMBIGUOUS
    state = _complete_rule_state(
        findings=synced,
        verification_results={"f_supported_amb": stored},
        observability_context={"needs_human_judgment": False, "review_complete": True},
    )
    issues = _verification_issues(state)
    assert issues == []
    assert _choose_validate_route(state, issues) == "generate_report"


def test_supported_material_ambiguity_still_escalates_when_judgment_is_requested() -> None:
    state, finding_a, _finding_b = contradictory_termination_state()
    stored = VerificationResult(
        finding_id=finding_a.finding_id,
        verdict=Verdict.SUPPORTED,
        explanation="Both notice clauses are quoted accurately.",
    )
    state["verification_results"] = {
        finding_a.finding_id: stored,
        "f_notice_90": VerificationResult(
            finding_id="f_notice_90",
            verdict=Verdict.SUPPORTED,
            explanation="The conflicting notice clause is quoted accurately.",
        ),
    }
    state["findings"] = synchronize_verification_mirrors(
        state["findings"], state["verification_results"]
    )
    state["observability_context"] = {
        "needs_human_judgment": True,
        "human_review_questions": ["Which termination notice period controls?"],
        "review_complete": False,
    }
    issues = _verification_issues(state)
    assert issues == []
    items = prepare_review_items(state)
    assert items
    assert _choose_validate_route(state, issues) == "prepare_human_review"


def test_conflicting_payment_deadlines_do_not_require_arithmetic() -> None:
    document = make_document(
        page_text=(
            "Customer shall pay invoices within 30 calendar days of receipt. "
            "Customer shall pay invoices within 45 calendar days of receipt."
        )
    )
    finding = _finding(
        "f_deadlines",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.MEDIUM,
        title="Conflicting payment deadlines",
        observation="The contract states both 30-day and 45-day payment deadlines.",
        evidence=[
            page_evidence(document, "within 30 calendar days of receipt"),
            page_evidence(document, "within 45 calendar days of receipt"),
        ],
        calculation_records=[],
        verification_status=Verdict.SUPPORTED,
    )
    assert calculation_issues([finding]) == []
    state = _complete_rule_state(
        document=document,
        findings={"f_deadlines": record_for(finding)},
        verification_results={
            "f_deadlines": VerificationResult(
                finding_id="f_deadlines",
                verdict=Verdict.SUPPORTED,
                explanation="Both deadline sentences appear in the contract.",
            )
        },
    )
    issues = validate_review_integrity(state)
    assert not any("calculation" in issue.explanation.lower() for issue in issues)


def test_calculation_records_stay_on_the_associated_finding() -> None:
    calculated = _finding(
        "f_fee_delta",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        calculation_records=[
            CalculationRecord(
                operation="subtract",
                input_values={"a": "300000", "b": "288000"},
                result="12000",
                currency="USD",
                unit="money",
            )
        ],
        verification_status=Verdict.SUPPORTED,
    )
    unrelated = _finding(
        "f_unrelated_fee",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        title="Monthly fee is payable in advance",
        observation="The monthly fee of $12,000 is due on the first business day.",
        calculation_records=[],
        verification_status=Verdict.SUPPORTED,
    )
    issues = calculation_issues([calculated, unrelated])
    assert issues == []
    mismatch = calculated.model_copy(
        update={
            "calculation_records": [
                CalculationRecord(
                    operation="subtract",
                    input_values={"a": "300000", "b": "288000"},
                    result="1",
                    currency="USD",
                )
            ]
        }
    )
    mismatch_issues = calculation_issues([mismatch, unrelated])
    assert len(mismatch_issues) == 1
    assert mismatch_issues[0].finding_id == "f_fee_delta"


def test_matching_calculator_tool_result_is_accepted_as_provenance() -> None:
    finding = _finding(
        "f_tool_calc",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        calculation_records=[
            CalculationRecord(
                operation="subtract",
                input_values={"a": "216000", "b": "204000"},
                result="12000",
            )
        ],
    )
    state = {
        "tool_results": {
            "calc-1": ToolResult(
                tool_call_id="calc-1",
                name="calculate",
                ok=True,
                content=(
                    '{"operation":"subtract","inputs":{"a":"216000","b":"204000"},'
                    '"result":"12000.00"}'
                ),
            )
        }
    }
    assert calculation_issues([finding], state) == []


def test_duplicate_verification_records_are_rejected() -> None:
    finding = _finding(
        "f_dup",
        status=FindingStatus.RISK_IDENTIFIED,
        verification_status=Verdict.SUPPORTED,
    )
    state = _complete_rule_state(
        findings={"f_dup": record_for(finding)},
        verification_results={
            "f_dup": VerificationResult(
                finding_id="f_dup",
                verdict=Verdict.SUPPORTED,
                explanation="First current record.",
            ),
            "other-key": VerificationResult(
                finding_id="f_dup",
                verdict=Verdict.SUPPORTED,
                explanation="Second current record for the same finding.",
            ),
        },
    )
    issues = validate_review_integrity(state)
    assert any("Duplicate current verification" in issue.explanation for issue in issues)


def test_repeated_human_review_is_not_reopened_without_new_evidence() -> None:
    state, finding_a, _ = contradictory_termination_state()
    items = prepare_review_items(state)
    state["human_review_items"] = {item.review_id: item for item in items}
    item = items[0]
    state["human_decisions"] = {
        item.review_id: HumanDecision(
            review_id=item.review_id,
            decision_type=DecisionType.LEAVE_UNRESOLVED,
            justification="Need the missing amendment.",
            reviewer="reviewer-1",
            timestamp=datetime.now(timezone.utc),
        )
    }
    resolved = finding_a.model_copy(
        update={"human_resolution": HumanResolutionStatus.UNRESOLVED}
    )
    state["findings"][finding_a.finding_id] = record_for(resolved)
    other = state["findings"]["f_notice_90"].current.model_copy(
        update={"human_resolution": HumanResolutionStatus.UNRESOLVED}
    )
    state["findings"]["f_notice_90"] = record_for(other)
    assert pending_review_items(state) == []
    assert prepare_review_items(state) == []


def test_invalid_rule_and_finding_associations_are_flagged() -> None:
    finding = make_finding(
        "f_assoc",
        status=FindingStatus.RISK_IDENTIFIED,
        with_evidence=True,
    ).model_copy(update={"rule_id": "FIN-99", "rule_ids": ["FIN-99"]})
    state = _complete_rule_state(
        findings={"f_assoc": record_for(finding)},
        verification_results={
            "f_assoc": VerificationResult(
                finding_id="f_assoc",
                verdict=Verdict.SUPPORTED,
                explanation="Checked.",
            )
        },
    )
    state["rule_outcomes"]["FIN-01"] = RuleOutcome(
        rule_id="FIN-01",
        classification=FindingStatus.CLEAR,
        finding_ids=["missing-finding"],
    )
    issues = validate_review_integrity(state)
    explanations = " ".join(issue.explanation for issue in issues)
    assert "FIN-99" in explanations
    assert "missing-finding" in explanations


def test_valid_supported_finding_needs_no_correction() -> None:
    finding = _finding(
        "f_clear_ok",
        status=FindingStatus.CLEAR,
        severity=Severity.NONE,
        verification_status=Verdict.SUPPORTED,
    )
    state = _complete_rule_state(
        findings={"f_clear_ok": record_for(finding)},
        verification_results={
            "f_clear_ok": VerificationResult(
                finding_id="f_clear_ok",
                verdict=Verdict.SUPPORTED,
                explanation="The quoted clause supports the clear finding.",
            )
        },
        observability_context={"review_complete": True, "needs_human_judgment": False},
    )
    issues = validate_review_integrity(state)
    assert issues == []
    assert _choose_validate_route(state, issues) == "generate_report"


def test_ambiguous_classification_alone_does_not_open_human_review() -> None:
    state, _ = supported_risk_state()
    document = state["document"]
    finding = review_finding(
        "f_open_wording",
        document=document,
        quote="commercially reasonable insurance",
        page_number=2,
        section_id="6.3",
        rule_id="RSK-01",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.MEDIUM,
        title="Insurance wording remains open",
        observation="The insurance standard is broad.",
        reasoning="The clause uses a qualitative standard.",
        alternatives=["A market policy is enough.", "A broader policy is required."],
        verification=Verdict.SUPPORTED,
    )
    state["findings"] = {"f_open_wording": record_for(finding)}
    state["verification_results"] = {
        "f_open_wording": VerificationResult(
            finding_id="f_open_wording",
            verdict=Verdict.SUPPORTED,
            explanation="The quoted insurance language supports that the standard is open.",
        )
    }
    assert prepare_review_items(state) == []


def test_review_item_from_another_analysis_is_rejected() -> None:
    state, _, _ = contradictory_termination_state()
    items = prepare_review_items(state)
    state["human_review_items"] = {item.review_id: item for item in items}
    state["analysis_id"] = "different-analysis"
    issues = validate_review_integrity(state)
    assert any("belongs to analysis" in issue.explanation for issue in issues)


def test_human_decision_must_reference_a_review_item() -> None:
    state = initial_review_state(make_document(), analysis_id="analysis-decision")
    state["review_rules"] = [sample_rule("FIN-01")]
    state["human_decisions"] = {
        "review-missing": HumanDecision(
            review_id="review-missing",
            decision_type=DecisionType.LEAVE_UNRESOLVED,
            justification="No item exists.",
            reviewer="reviewer-1",
            timestamp=datetime.now(timezone.utc),
        )
    }
    issues = validate_review_integrity(state)
    assert any("unknown review item" in issue.explanation for issue in issues)
