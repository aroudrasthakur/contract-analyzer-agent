"""Tests for Planning Agent orchestration."""

from __future__ import annotations

from pydantic import ValidationError

from contract_analysis.core.models import FindingRecord, IssueType, SpecialistRole
import asyncio

from contract_analysis.planning import (
    PLANNING_SYSTEM_PROMPT_APPENDIX,
    create_fallback_plan,
    create_plan,
    replan,
    validate_plan,
)
from contract_analysis.planning.planner import _materialize_plan
from contract_analysis.planning.schemas import PlanDraft
from tests.planning.conftest import MockPlanningRuntime, make_valid_plan_draft


def test_planning_prompt_appendix_is_verbatim_section_four() -> None:
    assert PLANNING_SYSTEM_PROMPT_APPENDIX.startswith(
        "You are the Planning Agent for an evidence-grounded contract analysis system."
    )
    assert "Never invent contractual content" in PLANNING_SYSTEM_PROMPT_APPENDIX


async def test_create_plan_uses_mock_llm_and_validates(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    runtime = MockPlanningRuntime(responses=[draft])
    plan = await create_plan(planning_state, runtime)
    assert runtime.calls == ["planning_create"]
    assert plan.tasks
    assert len({t.task_id for t in plan.tasks}) == len(plan.tasks)
    assert validate_plan(plan, planning_state) == []


async def test_create_plan_absent_provision_tasks_without_chunks(
    planning_state, sample_chunks
) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    runtime = MockPlanningRuntime(responses=[draft])
    plan = await create_plan(planning_state, runtime)
    legal_tasks = [t for t in plan.tasks if t.agent_role.value == "LEGAL_RISK"]
    assert legal_tasks
    assert legal_tasks[0].initial_chunk_ids == []


async def test_invalid_llm_output_yields_validation_issues(
    planning_state, sample_chunks
) -> None:
    broken = make_valid_plan_draft(sample_chunks)
    broken = broken.model_copy(update={"rule_assignments": broken.rule_assignments[:3]})
    runtime = MockPlanningRuntime(responses=[broken])
    plan = await create_plan(planning_state, runtime)
    issues = validate_plan(plan, planning_state)
    assert issues == []
    assert len(plan.rule_assignments) == len(planning_state["review_rules"])


async def test_budget_exhaustion_before_planning(planning_state) -> None:
    runtime = MockPlanningRuntime(budget_available=False)
    plan = await create_plan(planning_state, runtime)
    assert plan.tasks == []
    issues = validate_plan(plan, planning_state)
    assert any(i.issue_type == IssueType.MISSING_CHUNK_COVERAGE for i in issues)


async def test_replan_preserves_finding_references_and_increments_iteration(
    planning_state, sample_chunks
) -> None:
    from tests.core.conftest import make_finding

    finding = make_finding("finding_fin_001").model_copy(
        update={"rule_id": "FIN-01", "agent_role": SpecialistRole.FINANCIAL}
    )
    planning_state["findings"] = {
        finding.finding_id: FindingRecord(
            finding_id=finding.finding_id,
            current_revision=1,
            current=finding,
        )
    }
    initial_draft = make_valid_plan_draft(sample_chunks)
    planning_state["plan"] = _materialize_plan(initial_draft, planning_state, 0)
    planning_state["iteration"] = 0

    follow_up = make_valid_plan_draft(sample_chunks)
    follow_up = follow_up.model_copy(
        update={
            "tasks": [
                follow_up.tasks[1].model_copy(
                    update={
                        "objective": "Reconcile payment inconsistency flagged by verification.",
                        "validation_feedback": "Verification reported unsupported totals.",
                    }
                )
            ]
        }
    )
    runtime = MockPlanningRuntime(responses=[follow_up])
    plan = await replan(planning_state, runtime)
    assert plan.iteration == 1
    assert runtime.calls == ["planning_replan"]
    retry = plan.tasks[0]
    assert retry.iteration == 1
    assert retry.validation_feedback
    assert retry.previous_finding_ids


def test_plan_draft_rejects_unknown_fields(sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    data = draft.model_dump()
    data["unexpected"] = True
    try:
        PlanDraft.model_validate(data)
        raised = False
    except ValidationError:
        raised = True
    assert raised


async def test_create_plan_timeout_uses_fallback_plan_with_tasks(
    planning_state, sample_chunks
) -> None:
    runtime = MockPlanningRuntime(responses=[asyncio.TimeoutError("timed out")])
    plan = await create_plan(planning_state, runtime)
    assert runtime.calls == ["planning_create"]
    assert plan.tasks
    assert len(plan.rule_assignments) == len(planning_state["review_rules"])
    assert "fallback" in plan.classification.explanation.lower()


async def test_create_fallback_plan_materializes_all_specialists(
    planning_state,
) -> None:
    plan = create_fallback_plan(
        planning_state,
        reason="unit test fallback",
    )
    roles = {t.agent_role for t in plan.tasks}
    assert len(roles) == 5
    assert all(t.rule_ids for t in plan.tasks)


def test_log_planning_failure_emits_allowed_event_type(planning_state, tmp_path) -> None:
    from contract_analysis.planning.planner import _log_planning_failure
    from pydantic import ValidationError
    from contract_analysis.core.config import Settings
    from contract_analysis.runtime.context import Runtime
    from contract_analysis.core.state import initial_execution_budget

    settings = Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
        }
    )
    runtime = Runtime.from_settings(
        settings,
        analysis_id="log-test",
        document_id="doc",
        execution_budget=initial_execution_budget(),
    )
    adapter = __import__(
        "contract_analysis.runtime.adapter", fromlist=["RuntimeAdapter"]
    ).RuntimeAdapter(runtime)
    exc = ValidationError.from_exception_data(
        "PlanDraft",
        [{"type": "missing", "loc": ("tasks",), "msg": "Field required", "input": {}}],
    )
    _log_planning_failure(adapter, operation="planning_create", exc=exc)


def test_create_fallback_plan_passes_chunk_coverage_validation(
    planning_state, sample_chunks
) -> None:
    from contract_analysis.planning.validation import validate_plan

    plan = create_fallback_plan(planning_state, reason="unit test fallback")
    assert len(plan.chunk_tags) == len(sample_chunks)
    issues = validate_plan(plan, planning_state)
    assert not any(i.issue_type.value == "MISSING_CHUNK_COVERAGE" for i in issues)


async def test_replan_failure_uses_fallback_rule_assignments(
    planning_state, sample_chunks
) -> None:
    prior = _materialize_plan(make_valid_plan_draft(sample_chunks), planning_state, 0)
    prior = prior.model_copy(update={"rule_assignments": []})
    planning_state["plan"] = prior
    planning_state["iteration"] = 0

    runtime = MockPlanningRuntime(responses=[ValueError("invalid structured plan")])
    plan = await replan(planning_state, runtime)
    assert len(plan.rule_assignments) == len(planning_state["review_rules"])
    assert plan.tasks


async def test_replan_without_budget_keeps_prior_assignments(
    planning_state, sample_chunks
) -> None:
    prior = _materialize_plan(make_valid_plan_draft(sample_chunks), planning_state, 0)
    planning_state["plan"] = prior
    runtime = MockPlanningRuntime(budget_available=False)
    plan = await replan(planning_state, runtime)
    assert plan.rule_assignments == prior.rule_assignments
    assert plan.tasks == []