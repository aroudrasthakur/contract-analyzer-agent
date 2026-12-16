"""Tests for deterministic plan repair before validation."""

from __future__ import annotations

from contract_analysis.core.models import (
    AnalysisPlan,
    ChunkTag,
    ClauseChunk,
    Confidence,
    ContractClassification,
    ContractType,
    IssueType,
    SourceSpan,
    SpecialistRole,
)
from contract_analysis.core.ids import stable_id
from contract_analysis.graph.builder import route_after_validate_plan
from contract_analysis.observability.summaries import plan_validation_failure_summary
from contract_analysis.planning.planner import _materialize_plan
from contract_analysis.planning.repair import (
    ensure_plan_chunk_coverage,
    ensure_plan_task_coverage,
    repair_plan,
)
from contract_analysis.planning.validation import validate_plan
from tests.core.conftest import DOC_ID
from tests.planning.conftest import make_valid_plan_draft


def _extra_chunks(count: int) -> list[ClauseChunk]:
    chunks: list[ClauseChunk] = []
    for index in range(count):
        text = f"Section {index} contains substantive contractual language about topic {index}."
        span = SourceSpan(page_number=1, start_offset=0, end_offset=len(text))
        chunks.append(
            ClauseChunk(
                chunk_id=stable_id("chunk", "extra", str(index)),
                document_id=DOC_ID,
                section_id=f"sec_extra_{index}",
                heading=f"Section {index}",
                text=text,
                page_numbers=[1],
                source_spans=[span],
            )
        )
    return chunks


def test_materialize_capped_tags_still_passes_validation(planning_state, sample_chunks) -> None:
    extra = _extra_chunks(8)
    all_chunks = [*sample_chunks, *extra]
    planning_state["clause_chunks"] = all_chunks
    draft = make_valid_plan_draft(sample_chunks)
    draft = draft.model_copy(
        update={
            "chunk_tags": draft.chunk_tags + [
                ChunkTag(
                    chunk_id=c.chunk_id,
                    topics=["misc"],
                    rule_ids=[],
                    agent_roles=[SpecialistRole.COMPLETENESS],
                    rationale="extra",
                )
                for c in extra
            ]
        }
    )
    capped = _materialize_plan(draft, planning_state, iteration=0, chunk_tag_limit=3)
    assert len(capped.chunk_tags) == 3
    plan = repair_plan(capped, planning_state, include_rule_assignments=False)
    assert len(plan.chunk_tags) == len(all_chunks)
    assert validate_plan(plan, planning_state) == []


def test_ensure_plan_chunk_coverage_repairs_missing_agent_roles(
    planning_state, sample_chunks
) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    broken_tag = draft.chunk_tags[0].model_copy(update={"agent_roles": [], "topics": ["parties"]})
    plan = _materialize_plan(draft, planning_state, iteration=0, chunk_tag_limit=60)
    raw = plan.model_copy(
        update={"chunk_tags": [broken_tag, *plan.chunk_tags[1:]]},
    )
    fixed = ensure_plan_chunk_coverage(raw, planning_state)
    issues = validate_plan(fixed, planning_state)
    assert not any(i.issue_type == IssueType.MISSING_CHUNK_COVERAGE for i in issues)


def test_ensure_plan_task_coverage_adds_missing_rules(planning_state, sample_chunks) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    plan = _materialize_plan(draft, planning_state, iteration=0)
    trimmed_tasks = [t for t in plan.tasks if t.agent_role != SpecialistRole.LEGAL_RISK]
    broken = plan.model_copy(update={"tasks": trimmed_tasks})
    fixed = ensure_plan_task_coverage(broken, planning_state)
    issues = validate_plan(fixed, planning_state)
    assert not any(i.issue_type == IssueType.MISSING_RULE_EVALUATION for i in issues)
    assert any(t.agent_role == SpecialistRole.LEGAL_RISK for t in fixed.tasks)


def test_repair_plan_fills_missing_rule_assignments(planning_state) -> None:
    plan = AnalysisPlan(
        classification=ContractClassification(
            primary_type=ContractType.UNKNOWN,
            confidence=Confidence.LOW,
            explanation="test",
        ),
        rule_assignments=[],
        chunk_tags=[],
        tasks=[],
        iteration=0,
    )
    fixed = repair_plan(plan, planning_state)
    assert len(fixed.rule_assignments) == len(planning_state["review_rules"])
    assert len(fixed.chunk_tags) == len(planning_state["clause_chunks"])


def test_plan_validation_failure_summary_includes_samples(sample_chunks, planning_state) -> None:
    draft = make_valid_plan_draft(sample_chunks)
    tags = [t for t in draft.chunk_tags if t.chunk_id != sample_chunks[0].chunk_id]
    raw = _materialize_plan(
        draft.model_copy(update={"chunk_tags": tags}), planning_state, iteration=0, chunk_tag_limit=60
    )
    plan = raw.model_copy(update={"chunk_tags": tags})
    issues = validate_plan(plan, planning_state)
    summary = plan_validation_failure_summary(issues)
    assert summary["issue_count"] > 0
    assert "MISSING_CHUNK_COVERAGE" in summary["sample_explanations_by_type"]


def test_route_after_validate_plan_uses_replan_flag() -> None:
    state: dict = {"plan_validation_replan": True}
    assert route_after_validate_plan(state) == "planning_agent"  # type: ignore[arg-type]
    state["plan_validation_replan"] = False
    assert route_after_validate_plan(state) == "dispatch_tasks"  # type: ignore[arg-type]