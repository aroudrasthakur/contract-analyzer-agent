"""Phase 5 reporting, status, party, and verification correctness."""

from __future__ import annotations

from datetime import datetime, timezone

from contract_analysis.api.serialize import serialize_analysis, serialize_report_view
from contract_analysis.core.models import (
    AnalysisRunStatus,
    CitationMatchStatus,
    DecisionType,
    FindingStatus,
    HumanDecision,
    HumanResolutionStatus,
    InterpretationStatus,
    OverallStatus,
    Severity,
    Verdict,
    VerificationResult,
)
from contract_analysis.human_review import apply_human_decision, prepare_review_items
from contract_analysis.reporting import (
    aggregate_risks_detailed,
    build_report,
    build_report_view,
    determine_overall_status,
    determine_run_status,
    format_report_terminal,
)
from contract_analysis.reporting.llm_summary import build_summary_payload
from tests.human_review.review_fixtures import (
    contradictory_termination_state,
    review_finding,
)
from tests.reporting.test_review_reporting import _complete_review_state
from tests.validation.conftest import record_for, review_state
from tests.validation.conftest import make_finding


def _verified(finding_id: str, verdict: Verdict = Verdict.SUPPORTED) -> VerificationResult:
    return VerificationResult(
        finding_id=finding_id,
        verdict=verdict,
        explanation="Canonical stored verdict.",
    )


def test_established_legal_names_are_displayed_without_generic_replacement() -> None:
    finding = make_finding("f_party", with_evidence=True)
    finding = finding.model_copy(
        update={
            "affected_parties": [
                "Northbridge Analytics LLC",
                "Helio Retail Inc.",
                "Customer",
                "Provider",
            ]
        }
    )
    state = review_state(findings={"f_party": record_for(finding)})
    state["classification"] = state["classification"].model_copy(
        update={
            "explanation": (
                "The agreement is between Customer and Provider for hosted services."
            )
        }
    )
    view = build_report_view(state)
    assert "Northbridge Analytics LLC" in view.parties
    assert "Helio Retail Inc." in view.parties
    assert "Customer" not in view.parties
    assert "Provider" not in view.parties
    report = build_report(state)
    assert "Northbridge Analytics LLC" in report.executive_summary
    assert "Helio Retail Inc." in report.executive_summary


def test_parties_are_not_inferred_from_classification_narrative() -> None:
    finding = make_finding("f_clear", with_evidence=True)
    finding = finding.model_copy(update={"affected_parties": []})
    state = review_state(findings={"f_clear": record_for(finding)})
    state["classification"] = state["classification"].model_copy(
        update={
            "explanation": (
                'Northbridge Analytics LLC ("Provider") and Helio Retail Inc. ("Customer").'
            )
        }
    )
    view = build_report_view(state)
    assert view.parties == []
    assert "Northbridge Analytics LLC" not in (view.parties or [])


def test_ambiguous_supported_unresolved_keeps_independent_dimensions() -> None:
    finding = make_finding(
        "f_amb",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.HIGH,
        with_evidence=True,
    )
    finding = finding.model_copy(
        update={
            "verification_status": Verdict.AMBIGUOUS,
            "interpretation_status": InterpretationStatus.UNRESOLVED,
            "human_resolution": HumanResolutionStatus.UNRESOLVED,
        }
    )
    state = review_state(
        findings={"f_amb": record_for(finding)},
        verification_results={"f_amb": _verified("f_amb", Verdict.SUPPORTED)},
    )
    report = build_report(state)
    reported = next(
        item
        for item in (
            report.financial_findings
            + report.obligations_findings
            + report.legal_risk_findings
            + report.lifecycle_findings
            + report.completeness_findings
            + report.unresolved_findings
        )
        if item.finding_id == "f_amb"
    )
    assert reported.status == FindingStatus.AMBIGUOUS
    assert reported.severity == Severity.HIGH
    assert reported.verification_status == Verdict.SUPPORTED
    assert reported.interpretation_status == InterpretationStatus.UNRESOLVED
    assert reported.human_resolution == HumanResolutionStatus.UNRESOLVED
    assert any(item.finding_id == "f_amb" for item in report.verified_findings)
    assert any(item.finding_id == "f_amb" for item in report.unresolved_findings)
    view = build_report_view(state)
    matches = [line for line in view.verification_outcomes if line.startswith("f_amb:")]
    assert len(matches) == 1
    assert "SUPPORTED" in matches[0]
    assert "AMBIGUOUS" not in matches[0]


def test_human_acceptance_preserves_original_finding_and_evidence() -> None:
    state, finding_a, finding_b = contradictory_termination_state()
    items = prepare_review_items(state)
    item = items[0]
    state["human_review_items"] = {entry.review_id: entry for entry in items}
    original_quotes = [ev.exact_quote for ev in finding_a.evidence]
    original_status = finding_a.status
    result = apply_human_decision(
        state,
        {
            "decision_type": DecisionType.ACCEPT_INTERPRETATION,
            "selected_interpretation": item.alternative_interpretations[0],
            "justification": "Section 9.2 is the later controlling clause.",
            "reviewer": "reviewer-1",
        },
        item,
    )
    state["human_decisions"] = result["human_decisions"]
    state["findings"] = result["findings"]
    report = build_report(state)
    current = state["findings"][finding_a.finding_id].current
    assert current.status == original_status
    assert [ev.exact_quote for ev in current.evidence] == original_quotes
    assert current.human_resolution == HumanResolutionStatus.ACCEPTED
    assert current.interpretation_status == InterpretationStatus.RESOLVED
    assert report.human_decisions
    assert report.human_decisions[0].selected_interpretation
    assert "Human interpretations and decisions" in report.executive_summary
    view = build_report_view(state)
    pending_ids = {entry.review_id for entry in view.human_review_items}
    decided_ids = {decision.review_id for decision in view.human_decisions}
    assert decided_ids
    assert pending_ids.isdisjoint(decided_ids)
    terminal = format_report_terminal(view.report, view=view)
    for review_id in decided_ids:
        assert f"pending review {review_id}" not in terminal


def test_resolved_items_are_not_listed_as_unanswered_questions() -> None:
    state, _, _ = contradictory_termination_state()
    items = prepare_review_items(state)
    item = items[0]
    state["human_review_items"] = {item.review_id: item}
    state["human_decisions"] = {
        item.review_id: HumanDecision(
            review_id=item.review_id,
            decision_type=DecisionType.LEAVE_UNRESOLVED,
            selected_interpretation=None,
            justification="Need the amendment.",
            reviewer="reviewer-1",
            timestamp=datetime.now(timezone.utc),
        )
    }
    view = build_report_view(state)
    assert all(entry.review_id != item.review_id for entry in view.human_review_items)


def test_completed_review_without_unresolved_issues_is_complete() -> None:
    state = _complete_review_state()
    assert determine_overall_status(state) == OverallStatus.COMPLETE
    assert determine_run_status(state) == AnalysisRunStatus.COMPLETE
    report = build_report(state)
    assert report.overall_analysis_status == OverallStatus.COMPLETE


def test_deliberately_unresolved_issue_is_complete_with_unresolved() -> None:
    state = _complete_review_state()
    finding = state["findings"]["f_pay"].current.model_copy(
        update={
            "status": FindingStatus.AMBIGUOUS,
            "severity": Severity.HIGH,
            "interpretation_status": InterpretationStatus.UNRESOLVED,
            "human_resolution": HumanResolutionStatus.UNRESOLVED,
        }
    )
    state["findings"]["f_pay"] = record_for(finding)
    assert determine_overall_status(state) == OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES
    report = build_report(state)
    assert report.overall_analysis_status == OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES


def test_incomplete_analysis_is_not_reported_as_complete() -> None:
    state = _complete_review_state()
    state["run_status"] = AnalysisRunStatus.INCOMPLETE
    state["errors"] = ["Review repair stopped after 2 retries of the same error."]
    assert determine_overall_status(state) == OverallStatus.PARTIAL
    assert determine_run_status(state) == AnalysisRunStatus.INCOMPLETE
    report = build_report(state)
    assert report.overall_analysis_status != OverallStatus.COMPLETE
    view = build_report_view(state)
    assert view.run_status == AnalysisRunStatus.INCOMPLETE


def test_awaiting_human_keeps_waiting_run_status() -> None:
    state, _, _ = contradictory_termination_state()
    items = prepare_review_items(state)
    state["human_review_items"] = {item.review_id: item for item in items}
    state["run_status"] = AnalysisRunStatus.AWAITING_HUMAN
    assert determine_run_status(state) == AnalysisRunStatus.AWAITING_HUMAN
    assert determine_overall_status(state) != OverallStatus.COMPLETE


def test_high_unresolved_ambiguity_is_visible_when_substantiated_risk_is_none() -> None:
    finding = make_finding(
        "f_amb",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.HIGH,
        with_evidence=True,
    )
    finding = finding.model_copy(
        update={
            "interpretation_status": InterpretationStatus.UNRESOLVED,
            "verification_status": Verdict.SUPPORTED,
        }
    )
    state = review_state(
        findings={"f_amb": record_for(finding)},
        verification_results={"f_amb": _verified("f_amb")},
    )
    detailed = aggregate_risks_detailed(state)
    assert detailed.aggregation.overall_level == Severity.NONE
    assert detailed.highest_unresolved_severity == Severity.HIGH
    assert "f_amb" in detailed.unresolved_severity_finding_ids
    report = build_report(state)
    assert "Highest unresolved material issue severity: HIGH" in report.executive_summary
    assert "Highest substantiated commercial risk: NONE" in report.executive_summary


def test_duplicate_underlying_risk_counted_once() -> None:
    first = make_finding(
        "f1",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        with_evidence=True,
    )
    second = first.model_copy(update={"finding_id": "f2", "task_id": "task_f2"})
    state = review_state(
        findings={"f1": record_for(first), "f2": record_for(second)},
        verification_results={
            "f1": _verified("f1"),
            "f2": _verified("f2"),
        },
    )
    detailed = aggregate_risks_detailed(state)
    assert detailed.aggregation.counts_by_severity.get("HIGH") == 1
    assert detailed.aggregation.overall_level == Severity.HIGH


def test_canonical_verification_is_not_duplicated_in_report_view() -> None:
    finding = make_finding(
        "f_risk",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    )
    finding = finding.model_copy(update={"verification_status": Verdict.UNSUPPORTED})
    state = review_state(
        findings={"f_risk": record_for(finding)},
        verification_results={"f_risk": _verified("f_risk", Verdict.SUPPORTED)},
    )
    report = build_report(state)
    reported = next(
        item
        for item in (
            report.financial_findings
            + report.completeness_findings
            + report.unresolved_findings
        )
        if item.finding_id == "f_risk"
    )
    assert reported.verification_status == Verdict.SUPPORTED
    view = build_report_view(state)
    lines = [line for line in view.verification_outcomes if "f_risk" in line]
    assert len(lines) == 1
    assert "SUPPORTED" in lines[0]


def test_coverage_wording_does_not_claim_contractual_correctness() -> None:
    state = _complete_review_state()
    report = build_report(state)
    summary = report.executive_summary.lower()
    assert "rule coverage" in summary
    assert "does not measure semantic verification or contractual correctness" in summary
    assert "100% verified" not in summary
    payload = build_summary_payload(report, state)
    assert payload["coverage"]["coverage_is_not_contractual_correctness"] is True
    assert "highest_unresolved_material_issue_severity" in payload["risks"]
    assert "run_status" in payload


def test_serialize_overlays_canonical_verification() -> None:
    state = _complete_review_state()
    finding = state["findings"]["f_pay"].current.model_copy(
        update={"verification_status": Verdict.UNSUPPORTED}
    )
    state["findings"]["f_pay"] = record_for(finding)
    state["verification_results"] = {"f_pay": _verified("f_pay", Verdict.SUPPORTED)}
    payload = serialize_analysis(state, analysis_id=state["analysis_id"])
    serialized = next(item for item in payload["findings"] if item["finding_id"] == "f_pay")
    assert serialized["verification_status"] == "SUPPORTED"
    assert serialized["interpretation_status"] == "NOT_REQUIRED"
    report = build_report(state)
    state["final_report"] = report
    view = serialize_report_view(state)
    assert view is not None
    assert view["risk_detail"]["highest_unresolved_severity"] in {
        "NONE",
        "LOW",
        "MEDIUM",
        "HIGH",
        "CRITICAL",
    }


def test_citation_validity_is_independent_of_semantic_verification() -> None:
    finding = make_finding(
        "f_cite",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    )
    evidence = finding.evidence[0].model_copy(
        update={"citation_match": CitationMatchStatus.EXACT}
    )
    finding = finding.model_copy(
        update={
            "evidence": [evidence],
            "verification_status": Verdict.SUPPORTED,
        }
    )
    state = review_state(
        findings={"f_cite": record_for(finding)},
        verification_results={"f_cite": _verified("f_cite")},
    )
    report = build_report(state)
    reported = next(
        item
        for item in (
            report.financial_findings
            + report.completeness_findings
            + report.verified_findings
        )
        if item.finding_id == "f_cite"
    )
    assert reported.verification_status == Verdict.SUPPORTED
    assert reported.evidence[0].citation_match == CitationMatchStatus.EXACT
