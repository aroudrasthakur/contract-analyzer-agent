"""Deterministic consistency checks for materialized review state."""

from __future__ import annotations

from contract_analysis.agents.feedback import StructuredReviewFeedback
from contract_analysis.core.models import (
    CalculationRecord,
    Finding,
    FindingRecord,
    FindingStatus,
    InterpretationStatus,
    IssueType,
    RuleOutcome,
    Severity,
    ToolResult,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.reducers import merge_findings, merge_verification_results
from contract_analysis.validation.citations import persist_exact_citation_matches
from contract_analysis.validation.consistency import validate_review_consistency
from contract_analysis.validation.interpretation import (
    apply_interpretation_status,
    derive_interpretation_status,
    finding_materially_changed,
)
from tests.core.conftest import make_finding
from tests.validation.conftest import make_document, page_evidence, record_for, review_state


def _ambiguous_payment_finding() -> tuple[Finding, object]:
    document = make_document(
        page_text=(
            "Customer shall pay invoices within 30 calendar days of receipt. "
            "Customer shall pay invoices within 45 calendar days of receipt."
        )
    )
    finding = Finding(
        finding_id="F-001",
        rule_id="FIN-02",
        rule_ids=["FIN-02", "CMP-02", "CMP-03"],
        title="Conflicting payment deadlines",
        observation="Two payment deadlines are stated.",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        reasoning="Both deadlines govern the same invoices.",
        evidence=[
            page_evidence(document, "within 30 calendar days of receipt."),
            page_evidence(document, "within 45 calendar days of receipt."),
        ],
        alternative_interpretations=[
            "The 30-day deadline controls.",
            "The 45-day deadline controls.",
        ],
        missing_information=["Which payment deadline governs?"],
        verification_status=Verdict.SUPPORTED,
    )
    return finding, document


def test_risk_identified_with_competing_interpretations_is_unresolved() -> None:
    finding, _ = _ambiguous_payment_finding()
    assert finding.interpretation_status == InterpretationStatus.NOT_REQUIRED
    assert derive_interpretation_status(finding) == InterpretationStatus.UNRESOLVED
    derived = apply_interpretation_status(finding)
    assert derived.interpretation_status == InterpretationStatus.UNRESOLVED
    assert derived.status == FindingStatus.RISK_IDENTIFIED


def test_competing_payment_readings_cannot_remain_risk_identified() -> None:
    finding, document = _ambiguous_payment_finding()
    state = review_state(
        document,
        findings={"F-001": record_for(finding)},
        verification_results={
            "F-001": VerificationResult(
                finding_id="F-001",
                verdict=Verdict.SUPPORTED,
                explanation="Both quotations match the source.",
            )
        },
        rule_outcomes={
            "FIN-02": RuleOutcome(
                rule_id="FIN-02",
                classification=FindingStatus.RISK_IDENTIFIED,
                finding_ids=["F-001"],
            )
        },
    )
    issues = validate_review_consistency(state)
    types = {issue.issue_type for issue in issues}
    assert IssueType.INCONSISTENT_FINDING_CLASSIFICATION in types
    feedback = StructuredReviewFeedback().feedback_for_issues(issues)
    assert "Validation error: INCONSISTENT_FINDING_CLASSIFICATION" in feedback
    assert "classify the finding as AMBIGUOUS" in feedback
    assert "Return only the affected finding and rule outcomes." in feedback


def test_clear_rule_outcome_cannot_link_an_adverse_finding() -> None:
    finding = make_finding(
        "F-010",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    ).model_copy(update={"rule_id": "CMP-03", "rule_ids": ["CMP-03", "FIN-02"]})
    state = review_state(
        findings={"F-010": record_for(finding)},
        verification_results={
            "F-010": VerificationResult(
                finding_id="F-010",
                verdict=Verdict.SUPPORTED,
                explanation="Quoted language supports the finding.",
            )
        },
        rule_outcomes={
            "CMP-03": RuleOutcome(
                rule_id="CMP-03",
                classification=FindingStatus.CLEAR,
                finding_ids=["F-010"],
                notes="Aggregated as clear after review.",
            ),
            "FIN-02": RuleOutcome(
                rule_id="FIN-02",
                classification=FindingStatus.CLEAR,
                finding_ids=["F-010"],
            ),
        },
    )
    issues = validate_review_consistency(state)
    assert any(issue.issue_type == IssueType.INCONSISTENT_RULE_OUTCOME for issue in issues)
    assert {issue.rule_id for issue in issues if issue.issue_type == IssueType.INCONSISTENT_RULE_OUTCOME} >= {
        "CMP-03",
        "FIN-02",
    }


def test_supported_ambiguity_still_requires_human_review() -> None:
    finding, document = _ambiguous_payment_finding()
    finding = finding.model_copy(update={"status": FindingStatus.AMBIGUOUS})
    state = review_state(
        document,
        findings={"F-001": record_for(apply_interpretation_status(finding))},
        verification_results={
            "F-001": VerificationResult(
                finding_id="F-001",
                verdict=Verdict.SUPPORTED,
                explanation="Both quotations match the original pages.",
            )
        },
    )
    issues = validate_review_consistency(state)
    human = [issue for issue in issues if issue.issue_type == IssueType.AMBIGUITY]
    assert human
    assert human[0].requires_human_review is True


def test_missing_verification_on_adverse_finding() -> None:
    finding = make_finding(
        "F-020",
        status=FindingStatus.MISSING,
        severity=Severity.LOW,
    )
    state = review_state(findings={"F-020": record_for(finding)})
    issues = validate_review_consistency(state)
    assert any("no current semantic verification" in issue.explanation for issue in issues)


def test_calculation_record_must_match_recorded_tool_execution() -> None:
    finding = make_finding(
        "F-030",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    ).model_copy(
        update={
            "rule_id": "FIN-01",
            "calculation_records": [
                CalculationRecord(
                    calculation_id="calc_fee",
                    operation="subtract",
                    input_values={"a": "216000", "b": "204000"},
                    result="12000",
                )
            ],
        }
    )
    state = review_state(
        findings={"F-030": record_for(finding)},
        verification_results={
            "F-030": VerificationResult(
                finding_id="F-030",
                verdict=Verdict.SUPPORTED,
                explanation="The arithmetic is recorded.",
            )
        },
        tool_results={
            "call_1": ToolResult(
                tool_call_id="call_1",
                name="calculate",
                ok=True,
                content='{"operation":"subtract","inputs":{"a":"216000","b":"204000"},"result":"11000"}',
            )
        },
    )
    issues = validate_review_consistency(state)
    assert any("does not match the recorded calculator tool result" in issue.explanation for issue in issues)


def test_financial_discrepancy_requires_a_calculation_record() -> None:
    finding = make_finding(
        "F-031",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        with_evidence=True,
    ).model_copy(
        update={
            "rule_id": "FIN-01",
            "title": "Fee total mismatch",
            "observation": "The stated total does not match the recurring fees.",
            "reasoning": "The contract states a difference of $12,000.",
        }
    )
    state = review_state(
        findings={"F-031": record_for(finding)},
        verification_results={
            "F-031": VerificationResult(
                finding_id="F-031",
                verdict=Verdict.SUPPORTED,
                explanation="The quoted amounts differ.",
            )
        },
    )
    issues = validate_review_consistency(state)
    assert any("numeric discrepancy" in issue.explanation for issue in issues)


def test_valid_contractual_exception_is_not_forced_to_ambiguous() -> None:
    finding = make_finding(
        "F-040",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        with_evidence=True,
    ).model_copy(
        update={
            "rule_id": "RSK-01",
            "alternative_interpretations": [
                "The cap applies except for the listed confidentiality carve-out."
            ],
        }
    )
    assert derive_interpretation_status(finding) == InterpretationStatus.NOT_REQUIRED
    state = review_state(
        findings={"F-040": record_for(finding)},
        verification_results={
            "F-040": VerificationResult(
                finding_id="F-040",
                verdict=Verdict.SUPPORTED,
                explanation="The exception is express.",
            )
        },
        rule_outcomes={
            "RSK-01": RuleOutcome(
                rule_id="RSK-01",
                classification=FindingStatus.RISK_IDENTIFIED,
                finding_ids=["F-040"],
            )
        },
    )
    issues = validate_review_consistency(state)
    assert not any(
        issue.issue_type == IssueType.INCONSISTENT_FINDING_CLASSIFICATION for issue in issues
    )


def test_old_checkpoint_derives_interpretation_status() -> None:
    finding, _ = _ambiguous_payment_finding()
    payload = finding.model_dump()
    payload.pop("interpretation_status")
    loaded = Finding.model_validate(payload)
    assert loaded.interpretation_status == InterpretationStatus.NOT_REQUIRED
    assert derive_interpretation_status(loaded) == InterpretationStatus.UNRESOLVED


def test_successful_citation_match_is_persisted_as_exact() -> None:
    document = make_document()
    finding = make_finding("F-050", with_evidence=True)
    evidence = page_evidence(document, "Payment shall")
    finding = finding.model_copy(update={"evidence": [evidence]})
    assert finding.evidence[0].citation_match.value == "UNCHECKED"
    updated = persist_exact_citation_matches(
        review_state(document, findings={"F-050": record_for(finding)})
    )
    assert updated[0].evidence[0].citation_match.value == "EXACT"


def test_partial_correction_preserves_unaffected_findings() -> None:
    first = make_finding("keep")
    second = make_finding("change")
    merged = merge_findings(None, [first, second])
    revised = second.model_copy(update={"title": "Changed title"})
    merged = merge_findings(merged, [revised])
    assert merged["keep"].current.title == first.title
    assert merged["change"].current.title == "Changed title"


def test_modified_finding_invalidates_stale_verification() -> None:
    original = make_finding(
        "F-060",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    )
    revised = original.model_copy(update={"observation": "The payment period changed."})
    assert finding_materially_changed(original, revised)
    merged = merge_verification_results(
        {
            "F-060": VerificationResult(
                finding_id="F-060",
                verdict=Verdict.SUPPORTED,
                explanation="Earlier verification.",
            )
        },
        {"F-060": None},
    )
    assert "F-060" not in merged


def test_duplicate_verification_after_merge_keeps_one_current_result() -> None:
    merged = merge_verification_results(
        None,
        [
            VerificationResult(
                finding_id="F-070",
                verdict=Verdict.PARTIALLY_SUPPORTED,
                explanation="First.",
            ),
            VerificationResult(
                finding_id="F-070",
                verdict=Verdict.SUPPORTED,
                explanation="Second.",
            ),
        ],
    )
    assert list(merged) == ["F-070"]
    assert merged["F-070"].verdict == Verdict.SUPPORTED
    finding = make_finding(
        "F-070",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    ).model_copy(update={"verification_status": Verdict.SUPPORTED})
    state = review_state(
        findings={"F-070": FindingRecord(finding_id="F-070", current_revision=1, current=finding)},
        verification_results=merged,
    )
    issues = validate_review_consistency(state)
    assert not any("no current semantic verification" in issue.explanation for issue in issues)
