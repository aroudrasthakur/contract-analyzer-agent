from __future__ import annotations

from contract_analysis.core.models import (
    ContractType,
    ExecutionBudget,
    FindingStatus,
    OverallStatus,
    Severity,
    TaskOutcome,
    Verdict,
    VerificationResult,
)
from contract_analysis.runtime.termination import TerminationReason
from contract_analysis.reporting import (
    aggregate_risks,
    aggregate_risks_detailed,
    build_report,
    determine_overall_status,
    format_report_json,
)
from contract_analysis.validation import validate_citations
from tests.core.conftest import make_evidence
from tests.validation.conftest import base_state, make_finding, record_for


def test_risk_deduplication_counts_once() -> None:
    f1 = make_finding(
        "f1",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        with_evidence=True,
    )
    f2 = f1.model_copy(update={"finding_id": "f2", "task_id": "task_f2"})
    state = base_state(findings={"f1": record_for(f1), "f2": record_for(f2)})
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
    state = base_state(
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
    state = base_state(findings={})
    del state["classification"]
    report = build_report(state)
    assert report.classification.primary_type == ContractType.UNKNOWN
    assert "Classification unavailable" in report.classification.explanation


def test_failed_status_when_terminated_without_findings() -> None:
    state = base_state(findings={})
    state["execution_budget"] = ExecutionBudget(
        termination_reason=TerminationReason.NO_PROGRESS_THRESHOLD
    )
    state["task_outcomes"] = {
        "task_a": TaskOutcome.FAILED.value,
        "task_b": TaskOutcome.BUDGET_EXHAUSTED.value,
    }
    assert determine_overall_status(state) == OverallStatus.FAILED


def test_human_judgment_reason_does_not_force_partial() -> None:
    plain = base_state(findings={})
    marked = base_state(findings={})
    marked["execution_budget"] = ExecutionBudget(
        termination_reason=TerminationReason.HUMAN_JUDGMENT_REQUIRED
    )
    assert determine_overall_status(marked) == determine_overall_status(plain)


def test_partial_status_when_coverage_incomplete() -> None:
    state = base_state(findings={})
    assert determine_overall_status(state) == OverallStatus.PARTIAL


def test_complete_with_unresolved_when_ambiguous() -> None:
    from contract_analysis.core.models import ChunkTag, SpecialistRole

    fin = make_finding("f_fin", with_evidence=True).model_copy(update={"rule_id": "FIN-01"})
    gen = fin.model_copy(
        update={
            "finding_id": "f_gen",
            "task_id": "task_f_gen",
            "rule_id": "GEN-01",
            "agent_role": SpecialistRole.COMPLETENESS,
        }
    )
    amb = make_finding("f_amb", status=FindingStatus.AMBIGUOUS).model_copy(
        update={"rule_id": "GEN-01", "agent_role": SpecialistRole.COMPLETENESS}
    )
    amb = amb.model_copy(
        update={"alternative_interpretations": ["A", "B"], "related_chunk_ids": ["chunk_pay"]}
    )
    state = base_state(
        findings={
            "f_fin": record_for(fin),
            "f_gen": record_for(gen),
            "f_amb": record_for(amb),
        }
    )
    state["chunk_tags"] = {
        "chunk_pay": ChunkTag(
            chunk_id="chunk_pay",
            rule_ids=["FIN-01", "GEN-01"],
            agent_roles=[],
            rationale="Tagged",
        )
    }
    status = determine_overall_status(state)
    assert status == OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES


def test_build_report_json_round_trip() -> None:
    finding = make_finding("f_fin", with_evidence=True)
    state = base_state(findings={"f_fin": record_for(finding)})
    report = build_report(state)
    payload = format_report_json(report)
    assert "executive_summary" in payload
    assert report.rule_coverage


def test_invalid_citation_blocks_verified_section() -> None:
    ev = make_evidence(exact_quote="Not in page", start_offset=0, end_offset=11)
    finding = make_finding(
        "f_bad",
        status=FindingStatus.RISK_IDENTIFIED,
        with_evidence=False,
    )
    finding = finding.model_copy(update={"evidence": [ev]})
    state = base_state(findings={"f_bad": record_for(finding)})
    state["validation_issues"] = {
        i.issue_id: i for i in validate_citations(state)
    }
    report = build_report(state)
    assert all(vf.finding_id != "f_bad" for vf in report.verified_findings)