"""Evaluation helper tests using caller-supplied expected findings."""

from __future__ import annotations

from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractReport,
    ContractType,
    ExecutionMetrics,
    Finding,
    FindingStatus,
    OverallStatus,
    Severity,
)
from contract_analysis.evaluation import evaluate_report


def _finding() -> Finding:
    from contract_analysis.core.models import Evidence

    quote = "Customer shall pay a monthly fee of $1,000.00."
    evidence = Evidence(
        document_id="a" * 64,
        page_number=1,
        exact_quote=quote,
        start_offset=0,
        end_offset=len(quote),
    )
    return Finding(
        finding_id="finding_fee",
        rule_id="FIN-01",
        title="Monthly fee stated",
        observation="A monthly fee is stated.",
        status=FindingStatus.CLEAR,
        severity=Severity.NONE,
        reasoning="The fee clause states the monthly amount.",
        evidence=[evidence],
    )


def _report() -> ContractReport:
    finding = _finding()
    return ContractReport(
        analysis_id="eval-1",
        document_id="a" * 64,
        filename="fictional.pdf",
        classification=ContractClassification(
            primary_type=ContractType.SERVICE_AGREEMENT,
            confidence=Confidence.HIGH,
            explanation="Fictional services agreement.",
            evidence=[],
        ),
        executive_summary="Review complete.",
        financial_findings=[finding],
        verified_findings=[finding],
        execution_metrics=ExecutionMetrics(llm_calls=2, input_tokens=10, output_tokens=4),
        overall_analysis_status=OverallStatus.COMPLETE,
    )


def test_evaluate_report_requires_caller_supplied_expected_findings() -> None:
    result = evaluate_report(
        _report(),
        [
            {
                "rule_id": "FIN-01",
                "title": "Monthly fee stated",
                "status": "CLEAR",
                "quotes": ["Customer shall pay a monthly fee of $1,000.00."],
            }
        ],
        metrics={
            "human_waiting_seconds": 12.5,
            "active_execution_seconds": 3.0,
            "human_escalation_count": 0,
            "execution_metrics": {"llm_calls": 2, "tool_calls": 1, "total_tokens": 14},
        },
    )
    assert result.matched_finding_count == 1
    assert result.finding_recall == 1.0
    assert result.citation_support_rate == 1.0
    assert result.human_waiting_seconds == 12.5
    assert result.active_latency_seconds == 3.0
    assert result.human_waiting_seconds != result.active_latency_seconds
    assert "caller-supplied expected findings" in " ".join(result.notes)


def test_evaluate_report_does_not_invent_expected_findings() -> None:
    result = evaluate_report(_report(), [])
    assert result.expected_finding_count == 0
    assert result.finding_recall is None
