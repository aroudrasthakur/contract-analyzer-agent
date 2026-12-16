"""Planning Agent: classify, assign rules, tag chunks, generate tasks."""

from __future__ import annotations

import json
from collections import defaultdict

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisPlan,
    AnalysisTask,
    ChunkTag,
    Confidence,
    ContractClassification,
    ContractType,
    RuleAssignment,
)
from contract_analysis.core.state import AnalysisState
from contract_analysis.planning.prompts import PLANNING_SYSTEM_PROMPT_APPENDIX
from contract_analysis.planning.runtime import PlanningRuntime
from contract_analysis.planning.schemas import PlanDraft, TaskDraft
from contract_analysis.rules.loader import load_general_rules


def _rules_catalog(rules: list) -> str:
    lines = []
    for rule in rules:
        criteria = "; ".join(rule.criteria)
        lines.append(
            f"- {rule.rule_id} ({rule.name}): agent={rule.assigned_agent.value}; "
            f"criteria={criteria}"
        )
    return "\n".join(lines)


def _chunk_inventory(state: AnalysisState) -> str:
    parts: list[str] = []
    for chunk in state.get("clause_chunks", []):
        preview = chunk.text.replace("\n", " ").strip()
        if len(preview) > 240:
            preview = preview[:237] + "..."
        parts.append(
            f"- {chunk.chunk_id} section={chunk.section_id} heading={chunk.heading!r}: {preview}"
        )
    return "\n".join(parts) if parts else "(no chunks)"


def _validation_feedback(state: AnalysisState) -> str:
    issues = list(state.get("validation_issues", {}).values())
    if not issues:
        return ""
    lines = []
    for issue in sorted(issues, key=lambda i: i.issue_id):
        lines.append(
            f"- {issue.issue_type.value}: {issue.explanation}"
            + (f" [rule {issue.rule_id}]" if issue.rule_id else "")
        )
    return "\n".join(lines)


def _findings_summary(state: AnalysisState) -> str:
    records = state.get("findings", {})
    if not records:
        return ""
    lines = []
    for record in sorted(records.values(), key=lambda r: r.finding_id):
        finding = record.current
        lines.append(
            f"- {finding.finding_id} rule={finding.rule_id} status={finding.status.value}"
        )
    return "\n".join(lines)


def build_planning_user_prompt(state: AnalysisState, *, replan: bool = False) -> str:
    document = state["document"]
    rules = state.get("review_rules") or load_general_rules()
    sections = [
        f"analysis_id={state['analysis_id']}",
        f"filename={document.filename}",
        f"page_count={document.page_count}",
        f"iteration={state.get('iteration', 0)}",
        f"mode={'replan' if replan else 'initial_plan'}",
        "",
        "GENERAL REVIEW RULEBOOK:",
        _rules_catalog(rules),
        "",
        "CLAUSE INVENTORY:",
        _chunk_inventory(state),
    ]
    feedback = _validation_feedback(state)
    if feedback:
        sections.extend(["", "PRIOR VALIDATION FEEDBACK:", feedback])
    findings = _findings_summary(state)
    if findings:
        sections.extend(["", "EXISTING FINDINGS:", findings])
    completed = state.get("completed_task_ids", [])
    if completed:
        sections.extend(
            ["", "COMPLETED TASK IDS:", ", ".join(sorted(completed))]
        )
    policies = state.get("company_policies")
    if policies:
        sections.extend(
            [
                "",
                "COMPANY POLICIES:",
                json.dumps([p.model_dump(mode="json") for p in policies]),
            ]
        )
    return "\n".join(sections)


def _default_classification(document_id: str) -> ContractClassification:
    return ContractClassification(
        primary_type=ContractType.UNKNOWN,
        secondary_types=[],
        confidence=Confidence.LOW,
        explanation="Planning budget unavailable or planner produced no classification.",
        evidence=[],
    )


def _assign_task_ids(
    drafts: list[TaskDraft],
    *,
    analysis_id: str,
    iteration: int,
) -> list[AnalysisTask]:
    tasks: list[AnalysisTask] = []
    for index, draft in enumerate(drafts):
        task_id = stable_id(
            "task",
            analysis_id,
            draft.agent_role.value,
            ",".join(sorted(draft.rule_ids)),
            str(iteration),
            str(index),
            draft.objective.strip()[:96],
        )
        tasks.append(
            AnalysisTask(
                task_id=task_id,
                agent_role=draft.agent_role,
                rule_ids=list(draft.rule_ids),
                initial_chunk_ids=list(draft.initial_chunk_ids),
                objective=draft.objective,
                iteration=iteration,
                previous_finding_ids=list(draft.previous_finding_ids),
                validation_feedback=draft.validation_feedback,
            )
        )
    return tasks


def _group_task_drafts(drafts: list[TaskDraft]) -> list[TaskDraft]:
    """Merge multiple drafts per specialist when practical."""
    by_role: dict[str, list[TaskDraft]] = defaultdict(list)
    for draft in drafts:
        by_role[draft.agent_role.value].append(draft)

    merged: list[TaskDraft] = []
    for role in sorted(by_role):
        group = by_role[role]
        if len(group) == 1:
            merged.append(group[0])
            continue
        rule_ids: list[str] = []
        chunk_ids: list[str] = []
        objectives: list[str] = []
        prev_ids: list[str] = []
        feedback_parts: list[str] = []
        for item in group:
            for rid in item.rule_ids:
                if rid not in rule_ids:
                    rule_ids.append(rid)
            for cid in item.initial_chunk_ids:
                if cid not in chunk_ids:
                    chunk_ids.append(cid)
            if item.objective.strip():
                objectives.append(item.objective.strip())
            for fid in item.previous_finding_ids:
                if fid not in prev_ids:
                    prev_ids.append(fid)
            if item.validation_feedback.strip():
                feedback_parts.append(item.validation_feedback.strip())
        merged.append(
            TaskDraft(
                agent_role=group[0].agent_role,
                rule_ids=rule_ids,
                initial_chunk_ids=chunk_ids,
                objective=" | ".join(objectives) if objectives else "Follow-up analysis.",
                previous_finding_ids=prev_ids,
                validation_feedback=" | ".join(feedback_parts),
            )
        )
    return merged


def _materialize_plan(
    draft: PlanDraft,
    state: AnalysisState,
    iteration: int,
) -> AnalysisPlan:
    task_drafts = _group_task_drafts(draft.tasks)
    tasks = _assign_task_ids(
        task_drafts,
        analysis_id=state["analysis_id"],
        iteration=iteration,
    )
    return AnalysisPlan(
        classification=draft.classification,
        rule_assignments=list(draft.rule_assignments),
        chunk_tags=list(draft.chunk_tags),
        tasks=tasks,
        iteration=iteration,
    )


def _fallback_mandatory_assignments(rules: list) -> list[RuleAssignment]:
    return [
        RuleAssignment(
            rule_id=rule.rule_id,
            applicable=True,
            applicability_reason="Default applicable pending planner output.",
        )
        for rule in rules
    ]


async def create_plan(state: AnalysisState, runtime: PlanningRuntime) -> AnalysisPlan:
    """Run the Planning Agent to build the initial analysis plan."""
    iteration = int(state.get("iteration", 0))
    rules = state.get("review_rules") or load_general_rules()

    if not runtime.planning_budget_available():
        return AnalysisPlan(
            classification=_default_classification(state["document"].document_id),
            rule_assignments=_fallback_mandatory_assignments(rules),
            chunk_tags=[],
            tasks=[],
            iteration=iteration,
        )

    draft = await runtime.structured_llm(
        operation="planning_create",
        system_prompt=PLANNING_SYSTEM_PROMPT_APPENDIX,
        user_prompt=build_planning_user_prompt(state, replan=False),
        response_model=PlanDraft,
    )
    return _materialize_plan(draft, state, iteration)


def _finding_ids_for_rules(state: AnalysisState, rule_ids: list[str]) -> list[str]:
    wanted = set(rule_ids)
    ids: list[str] = []
    for record in state.get("findings", {}).values():
        if record.current.rule_id in wanted:
            ids.append(record.finding_id)
    return sorted(ids)


async def replan(state: AnalysisState, runtime: PlanningRuntime) -> AnalysisPlan:
    """Produce targeted follow-up tasks without discarding prior findings."""
    prior = state.get("plan")
    iteration = int(state.get("iteration", 0)) + 1

    if prior is not None and not runtime.planning_budget_available():
        return AnalysisPlan(
            classification=prior.classification,
            rule_assignments=list(prior.rule_assignments),
            chunk_tags=list(prior.chunk_tags),
            tasks=[],
            iteration=iteration,
        )

    if not runtime.planning_budget_available():
        rules = state.get("review_rules") or load_general_rules()
        return AnalysisPlan(
            classification=_default_classification(state["document"].document_id),
            rule_assignments=_fallback_mandatory_assignments(rules),
            chunk_tags=[],
            tasks=[],
            iteration=iteration,
        )

    draft = await runtime.structured_llm(
        operation="planning_replan",
        system_prompt=PLANNING_SYSTEM_PROMPT_APPENDIX,
        user_prompt=build_planning_user_prompt(state, replan=True),
        response_model=PlanDraft,
    )

    enriched_tasks: list[TaskDraft] = []
    for task_draft in draft.tasks:
        finding_ids = list(task_draft.previous_finding_ids)
        for fid in _finding_ids_for_rules(state, task_draft.rule_ids):
            if fid not in finding_ids:
                finding_ids.append(fid)
        if not task_draft.validation_feedback.strip():
            feedback = _validation_feedback(state)
        else:
            feedback = task_draft.validation_feedback
        enriched_tasks.append(
            task_draft.model_copy(
                update={
                    "previous_finding_ids": finding_ids,
                    "validation_feedback": feedback,
                }
            )
        )
    draft = draft.model_copy(update={"tasks": enriched_tasks})
    return _materialize_plan(draft, state, iteration)