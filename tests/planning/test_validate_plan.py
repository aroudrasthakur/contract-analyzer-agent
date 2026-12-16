"""Tests for deterministic plan validation."""

from __future__ import annotations

from contract_analysis.core.models import (
    AnalysisPlan,
    AnalysisTask,
    ChunkTag,
    Confidence,
    ContractClassification,
    ContractType,
    ExecutionBudget,
    IssueType,
    RuleAssignment,
    SpecialistRole,
)
from contract_analysis.planning.planner import _materialize_plan
from contract_analysis.planning.validation import validate_plan
from contract_analysis.rules import MANDATORY_RULE_IDS, load_general_rules
from tests.planning.conftest import make_valid_plan_draft


def test_valid_plan_produces_no_issues(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    plan = _materialize_plan(draft, planning_state, iteration=0)
    issues = validate_plan(plan, planning_state)
    assert issues == []


def test_mandatory_rule_marked_not_applicable(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    assignments = []
    for assignment in draft.rule_assignments:
        if assignment.rule_id == "GEN-01":
            assignments.append(
                assignment.model_copy(
                    update={"applicable": False, "applicability_reason": "skip"}
                )
            )
        else:
            assignments.append(assignment)
    draft = draft.model_copy(update={"rule_assignments": assignments})
    plan = _materialize_plan(draft, planning_state, iteration=0)
    issues = validate_plan(plan, planning_state)
    assert any(
        i.issue_type == IssueType.INVALID_APPLICABILITY and i.rule_id == "GEN-01"
        for i in issues
    )


def test_excluded_rule_requires_justification(planning_state, sample_chunks) -> None:
    rules = load_general_rules()
    optional = next(r.rule_id for r in rules if r.rule_id not in MANDATORY_RULE_IDS)
    draft = make_valid_plan_draft(sample_chunks)
    assignments = []
    for assignment in draft.rule_assignments:
        if assignment.rule_id == optional:
            assignments.append(
                assignment.model_copy(
                    update={"applicable": False, "applicability_reason": "   "}
                )
            )
        else:
            assignments.append(assignment)
    draft = draft.model_copy(update={"rule_assignments": assignments})
    plan = _materialize_plan(draft, planning_state, iteration=0)
    issues = validate_plan(plan, planning_state)
    assert any(
        i.issue_type == IssueType.INVALID_APPLICABILITY and i.rule_id == optional
        for i in issues
    )


def test_invalid_chunk_and_agent_task_references(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    bad_task = draft.tasks[0].model_copy(
        update={
            "initial_chunk_ids": ["missing_chunk"],
            "rule_ids": ["FIN-01"],
            "agent_role": SpecialistRole.COMPLETENESS,
        }
    )
    draft = draft.model_copy(update={"tasks": [bad_task]})
    plan = _materialize_plan(draft, planning_state, iteration=0)
    issues = validate_plan(plan, planning_state)
    types = {i.issue_type for i in issues}
    assert IssueType.MISSING_CHUNK_COVERAGE in types
    assert IssueType.INVALID_APPLICABILITY in types
    assert IssueType.MISSING_RULE_EVALUATION in types


def test_chunk_tagging_requires_coverage_and_allows_multi_tag(
    planning_state, sample_chunks
) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    tags = [t for t in draft.chunk_tags if t.chunk_id != sample_chunks[2].chunk_id]
    draft = draft.model_copy(update={"chunk_tags": tags})
    plan = _materialize_plan(draft, planning_state, iteration=0)
    issues = validate_plan(plan, planning_state)
    assert any(
        i.issue_type == IssueType.MISSING_CHUNK_COVERAGE
        and sample_chunks[2].chunk_id in i.related_chunk_ids
        for i in issues
    )

    draft = make_valid_plan_draft(sample_chunks)
    term_tag = next(t for t in draft.chunk_tags if t.chunk_id == sample_chunks[2].chunk_id)
    assert len(term_tag.agent_roles) == 2
    plan = _materialize_plan(draft, planning_state, iteration=0)
    assert validate_plan(plan, planning_state) == []


def test_budget_exhausted_flags_tasks(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    plan = _materialize_plan(draft, planning_state, iteration=0)
    planning_state["execution_budget"] = ExecutionBudget(termination_reason="token_cap")
    issues = validate_plan(plan, planning_state)
    assert issues
    assert all(i.issue_type == IssueType.BUDGET_EXHAUSTED for i in issues)


def test_missing_rule_assignments_detected(planning_state) -> None:
    plan = AnalysisPlan(
        classification=ContractClassification(
            primary_type=ContractType.UNKNOWN,
            confidence=Confidence.LOW,
            explanation="incomplete",
        ),
        rule_assignments=[],
        chunk_tags=[],
        tasks=[],
    )
    issues = validate_plan(plan, planning_state)
    assert any(i.issue_type == IssueType.INVALID_APPLICABILITY for i in issues)


def test_duplicate_task_ids(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    plan = _materialize_plan(draft, planning_state, iteration=0)
    duplicate = plan.tasks[0].model_copy()
    broken = plan.model_copy(update={"tasks": [plan.tasks[0], duplicate]})
    issues = validate_plan(broken, planning_state)
    assert any(i.issue_type == IssueType.INCOMPLETE_ANALYSIS for i in issues)


def test_retry_task_must_include_feedback(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    plan = _materialize_plan(draft, planning_state, iteration=1)
    retry_task = plan.tasks[0].model_copy(
        update={
            "iteration": 1,
            "validation_feedback": "",
            "previous_finding_ids": [],
        }
    )
    broken = plan.model_copy(update={"tasks": [retry_task], "iteration": 1})
    issues = validate_plan(broken, planning_state)
    assert any(i.issue_type == IssueType.INCOMPLETE_ANALYSIS for i in issues)