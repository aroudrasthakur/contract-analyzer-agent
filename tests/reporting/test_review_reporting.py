from __future__ import annotations

from contract_analysis.core.models import (
    AnalysisRunStatus,
    Confidence,
    ContractClassification,
    ContractType,
    DecisionType,
    FindingStatus,
    OverallStatus,
    RuleAssignment,
    RuleOutcome,
    Severity,
    Verdict,
)
from contract_analysis.core.state import initial_review_state
from contract_analysis.human_review import apply_human_decision, prepare_review_items
from contract_analysis.reporting import (
    aggregate_risks_detailed,
    build_report,
    build_report_view,
    determine_overall_status,
    determine_run_status,
    format_report_json,
    format_report_terminal,
)
from tests.human_review.review_fixtures import (
    contradictory_termination_state,
    review_finding,
    supported_risk_state,
)
from tests.validation.conftest import (
    make_document,
    record_for,
    sample_rule,
)


def _complete_review_state():
    document = make_document()
    rules = [sample_rule("FIN-01"), sample_rule("GEN-01")]
    finding = review_finding(
        "f_pay",
        document=document,
        quote="thirty (30) days",
        page_number=1,
        section_id="sec_payment",
        rule_id="FIN-01",
        status=FindingStatus.CLEAR,
        severity=Severity.NONE,
        title="Payment timing",
        observation="Payment is due within thirty days of invoice.",
        reasoning="The payment clause states the period.",
        verification=Verdict.SUPPORTED,
        parties=["Customer"],
    )
    gen = finding.model_copy(
        update={
            "finding_id": "f_gen",
            "rule_id": "GEN-01",
            "title": "Parties identified",
            "observation": "The fictional clause identifies payment timing.",
        }
    )
    state = initial_review_state(document, review_rules=rules, analysis_id="review-complete")
    state["classification"] = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Fictional payment services.",
        evidence=[],
    )
    state["rule_applicability"] = {
        "FIN-01": RuleAssignment(
            rule_id="FIN-01", applicable=True, applicability_reason="Payment clause present."
        ),
        "GEN-01": RuleAssignment(
            rule_id="GEN-01", applicable=True, applicability_reason="Mandatory identification."
        ),
    }
    state["rule_outcomes"] = {
        "FIN-01": RuleOutcome(
            rule_id="FIN-01", classification=FindingStatus.CLEAR, finding_ids=["f_pay"]
        ),
        "GEN-01": RuleOutcome(
            rule_id="GEN-01", classification=FindingStatus.CLEAR, finding_ids=["f_gen"]
        ),
    }
    state["findings"] = {"f_pay": record_for(finding), "f_gen": record_for(gen)}
    state["run_status"] = AnalysisRunStatus.COMPLETE
    return state


def test_partially_supported_risk_not_fully_verified() -> None:
    state, finding = supported_risk_state()
    partial = finding.model_copy(update={"verification_status": Verdict.PARTIALLY_SUPPORTED})
    state["findings"] = {"f_risk": record_for(partial)}
    detailed = aggregate_risks_detailed(state)
    assert "f_risk" in detailed.partially_supported_risk_ids
    assert "f_risk" not in detailed.supported_risk_ids
    report = build_report(state)
    assert all(f.finding_id != "f_risk" for f in report.verified_findings)
    assert "Partially supported" in report.executive_summary or any(
        f.finding_id == "f_risk" for f in report.unresolved_findings
    )


def test_review_report_groups_by_rule_prefix_without_agent_role() -> None:
    state = _complete_review_state()
    report = build_report(state)
    assert any(f.finding_id == "f_pay" for f in report.financial_findings)
    assert all(f.agent_role is None for f in report.financial_findings)


def test_complete_status_with_supported_risk() -> None:
    state, finding = supported_risk_state()
    gen = finding.model_copy(
        update={
            "finding_id": "f_gen",
            "rule_id": "GEN-01",
            "status": FindingStatus.CLEAR,
            "severity": Severity.NONE,
            "title": "Identification",
        }
    )
    # supported_risk_state only loads RSK-01; complete coverage needs that rule evaluated.
    state["rule_applicability"] = {
        "RSK-01": RuleAssignment(
            rule_id="RSK-01", applicable=True, applicability_reason="Risk clause present."
        )
    }
    state["findings"]["f_risk"] = record_for(
        finding.model_copy(update={"verification_status": Verdict.SUPPORTED})
    )
    state["run_status"] = AnalysisRunStatus.COMPLETE
    assert determine_overall_status(state) == OverallStatus.COMPLETE
    report = build_report(state)
    assert report.overall_analysis_status == OverallStatus.COMPLETE


def test_complete_with_unresolved_after_leave_unresolved() -> None:
    state, _, _ = contradictory_termination_state()
    # Coverage for this fixture is incomplete unless remaining rules have findings.
    items = prepare_review_items(state)
    item = items[0]
    state["human_review_items"] = {item.review_id: item}
    result = apply_human_decision(
        state,
        {
            "decision_type": DecisionType.LEAVE_UNRESOLVED,
            "justification": "Need the amendment.",
            "reviewer": "reviewer-1",
        },
        item,
    )
    state["human_decisions"] = result["human_decisions"]
    state["findings"] = result["findings"]
    # Add findings for remaining rules so status is driven by the unresolved decision.
    document = state["document"]
    for rule_id, finding_id in (("GEN-01", "f_gen"), ("CMP-01", "f_cmp")):
        extra = review_finding(
            finding_id,
            document=document,
            quote="thirty (30) days written notice",
            page_number=1,
            section_id="4.1",
            rule_id=rule_id,
            status=FindingStatus.CLEAR,
            severity=Severity.NONE,
            title=rule_id,
            observation="Reviewed.",
            reasoning="Reviewed.",
            verification=Verdict.SUPPORTED,
        )
        state["findings"][finding_id] = record_for(extra)
        state["rule_outcomes"][rule_id] = RuleOutcome(
            rule_id=rule_id,
            classification=FindingStatus.CLEAR,
            finding_ids=[finding_id],
        )
    state["rule_outcomes"]["LIF-01"] = RuleOutcome(
        rule_id="LIF-01",
        classification=FindingStatus.AMBIGUOUS,
        finding_ids=["f_notice_30", "f_notice_90"],
    )
    status = determine_overall_status(state)
    assert status == OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES
    report = build_report(state)
    assert report.human_decisions
    assert report.human_decisions[0].decision_type == DecisionType.LEAVE_UNRESOLVED
    assert "LEAVE_UNRESOLVED" in report.executive_summary


def test_partial_status_when_coverage_incomplete() -> None:
    document = make_document()
    state = initial_review_state(
        document, review_rules=[sample_rule("FIN-01")], analysis_id="review-partial"
    )
    assert determine_overall_status(state) == OverallStatus.INCOMPLETE


def test_incomplete_execution_is_not_complete() -> None:
    state = _complete_review_state()
    state["run_status"] = AnalysisRunStatus.INCOMPLETE
    state["errors"] = ["GraphRecursionError: recursion limit reached"]
    assert determine_overall_status(state) == OverallStatus.INCOMPLETE
    assert determine_run_status(state) == AnalysisRunStatus.INCOMPLETE


def test_awaiting_human_run_status() -> None:
    state, _, _ = contradictory_termination_state()
    items = prepare_review_items(state)
    state["human_review_items"] = {item.review_id: item for item in items}
    state["run_status"] = AnalysisRunStatus.AWAITING_HUMAN
    assert determine_run_status(state) == AnalysisRunStatus.AWAITING_HUMAN
    assert determine_overall_status(state) != OverallStatus.COMPLETE


def test_json_and_terminal_report_formatting() -> None:
    state = _complete_review_state()
    view = build_report_view(state)
    terminal = format_report_terminal(view.report, view=view)
    payload = format_report_json(view.report, view=view)
    assert "1. Contract identification" in terminal
    assert "20. Execution metrics" in terminal
    assert "executive_summary" in payload
    assert "run_status" in payload
    assert view.report.filename in terminal


def test_failed_status_without_document_findings() -> None:
    document = make_document()
    state = initial_review_state(document, analysis_id="review-failed")
    state["run_status"] = AnalysisRunStatus.FAILED
    state["errors"] = ["PDF parse failed"]
    assert determine_overall_status(state) == OverallStatus.FAILED
