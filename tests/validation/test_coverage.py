from __future__ import annotations

from contract_analysis.core.models import FindingStatus, IssueType
from contract_analysis.validation import compute_coverage_metrics, validate_rule_coverage
from tests.validation.conftest import base_state, make_finding, record_for, sample_rule


def test_complete_rule_coverage_when_findings_present() -> None:
    fin = make_finding("f_fin", with_evidence=True).model_copy(update={"rule_id": "FIN-01"})
    gen = fin.model_copy(
        update={
            "finding_id": "f_gen",
            "task_id": "task_f_gen",
            "rule_id": "GEN-01",
            "agent_role": "COMPLETENESS",
        }
    )
    from contract_analysis.core.models import SpecialistRole

    gen = gen.model_copy(update={"agent_role": SpecialistRole.COMPLETENESS})
    state = base_state(
        findings={"f_fin": record_for(fin), "f_gen": record_for(gen)},
        completed_task_ids=["task_f_fin", "task_f_gen"],
    )
    from contract_analysis.core.models import ChunkTag

    state["chunk_tags"] = {
        "chunk_pay": ChunkTag(
            chunk_id="chunk_pay",
            rule_ids=["FIN-01", "GEN-01"],
            agent_roles=[],
            rationale="reviewed",
        )
    }
    issues = validate_rule_coverage(state)
    missing_finding_issues = [
        i for i in issues if i.issue_type == IssueType.MISSING_RULE_EVALUATION
    ]
    assert not missing_finding_issues
    metrics = compute_coverage_metrics(state)
    assert metrics.missing_evaluations == 0
    assert metrics.evaluated_rules == 2


def test_incomplete_rule_coverage_flags_missing_findings() -> None:
    state = base_state(findings={})
    issues = validate_rule_coverage(state)
    assert any(i.issue_type == IssueType.MISSING_RULE_EVALUATION for i in issues)
    metrics = compute_coverage_metrics(state)
    assert metrics.missing_evaluations >= 1