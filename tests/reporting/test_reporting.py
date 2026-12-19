from __future__ import annotations

from contract_analysis.core.models import (
    AnalysisRunStatus,
    ContractType,
    FindingStatus,
    OverallStatus,
    Severity,
    Verdict,
    VerificationResult,
)
from contract_analysis.reporting import (
    aggregate_risks,
    aggregate_risks_detailed,
    build_report,
    determine_overall_status,
    format_report_json,
)
from contract_analysis.validation import validate_citations
from tests.core.conftest import make_evidence
from tests.validation.conftest import make_finding, record_for, review_state


def test_risk_deduplication_counts_once() -> None:
    f1 = make_finding(
        "f1",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        with_evidence=True,
    )
    f2 = f1.model_copy(update={"finding_id": "f2", "task_id": "task_f2"})
    state = review_state(findings={"f1": record_for(f1), "f2": record_for(f2)})
    detailed = aggregate_risks_detailed(state)
    assert len(detailed.deduped_concerns) == 1
    agg = aggregate_risks(state)
    assert agg.counts_by_severity.get("HIGH") == 1


def test_unsupported_finding_not_listed_as_verified() -> None:
    finding = make_finding(
        "f_unv",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    )
    state = review_state(
        findings={"f_unv": record_for(finding)},
        verification_results={
            "f_unv": VerificationResult(
                finding_id="f_unv",
                verdict=Verdict.UNSUPPORTED,
                explanation="Quote does not support conclusion.",
            )
        },
    )
    report = build_report(state)
    assert all(vf.finding_id != "f_unv" for vf in report.verified_findings)
    assert any(uf.finding_id == "f_unv" for uf in report.unresolved_findings)


def test_build_report_without_top_level_classification() -> None:
    state = review_state(findings={})
    state["classification"] = None
    report = build_report(state)
    assert report.classification.primary_type == ContractType.UNKNOWN
    assert "Classification unavailable" in report.classification.explanation


def test_failed_status_when_run_failed_without_findings() -> None:
    state = review_state(findings={})
    state["run_status"] = AnalysisRunStatus.FAILED
    assert determine_overall_status(state) == OverallStatus.FAILED


def test_partial_status_when_coverage_incomplete() -> None:
    state = review_state(findings={})
    assert determine_overall_status(state) == OverallStatus.INCOMPLETE


def test_build_report_json_round_trip() -> None:
    finding = make_finding("f_fin", with_evidence=True)
    state = review_state(findings={"f_fin": record_for(finding)})
    report = build_report(state)
    payload = format_report_json(report)
    assert "executive_summary" in payload
    assert report.rule_coverage is not None


def test_invalid_citation_blocks_verified_section() -> None:
    ev = make_evidence(exact_quote="Not in page", start_offset=0, end_offset=11, chunk_id="")
    finding = make_finding(
        "f_bad",
        status=FindingStatus.RISK_IDENTIFIED,
        with_evidence=False,
    )
    finding = finding.model_copy(update={"evidence": [ev]})
    state = review_state(findings={"f_bad": record_for(finding)})
    state["validation_issues"] = {
        i.issue_id: i for i in validate_citations(state)
    }
    report = build_report(state)
    assert all(vf.finding_id != "f_bad" for vf in report.verified_findings)
