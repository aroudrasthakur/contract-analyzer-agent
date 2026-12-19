from __future__ import annotations

from contract_analysis.core.models import FindingStatus, IssueType, RuleAssignment, RuleOutcome
from contract_analysis.validation import compute_coverage_metrics, validate_rule_coverage
from tests.validation.conftest import make_finding, record_for, review_state


def test_review_state_coverage_uses_applicability_and_outcomes() -> None:
    finding = make_finding("f_fin", with_evidence=True).model_copy(update={"rule_id": "FIN-01"})
    state = review_state(
        findings={"f_fin": record_for(finding)},
        rule_applicability={
            "FIN-01": RuleAssignment(
                rule_id="FIN-01",
                applicable=True,
                applicability_reason="Payment clause present.",
            )
        },
        rule_outcomes={
            "FIN-01": RuleOutcome(
                rule_id="FIN-01",
                classification=FindingStatus.CLEAR,
                finding_ids=["f_fin"],
            )
        },
    )
    issues = validate_rule_coverage(state)
    missing = [i for i in issues if i.issue_type == IssueType.MISSING_RULE_EVALUATION]
    assert not missing
    metrics = compute_coverage_metrics(state)
    assert metrics.evaluated_rules == 1
    assert metrics.substantive_chunks == 0


def test_review_state_incomplete_coverage_flags_missing_outcomes() -> None:
    state = review_state(findings={})
    issues = validate_rule_coverage(state)
    assert any(i.issue_type == IssueType.MISSING_RULE_EVALUATION for i in issues)
    metrics = compute_coverage_metrics(state)
    assert metrics.missing_evaluations >= 1
