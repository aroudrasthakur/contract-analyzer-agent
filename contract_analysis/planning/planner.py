"""Planning Agent: classify, assign rules, tag chunks, generate tasks."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict

from openai import APIConnectionError, APITimeoutError, RateLimitError
from pydantic import ValidationError

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisPlan,
    AnalysisTask,
    ChunkTag,
    Confidence,
    ContractClassification,
    ContractType,
    RuleAssignment,
    SpecialistRole,
)
from contract_analysis.core.state import AnalysisState
from contract_analysis.planning.prompts import PLANNING_SYSTEM_PROMPT_APPENDIX
from contract_analysis.planning.runtime import PlanningRuntime
from contract_analysis.planning.normalize import plan_draft_from_llm
from contract_analysis.planning.repair import repair_plan
from contract_analysis.planning.schemas import PlanDraft, PlanDraftLlm, TaskDraft
from contract_analysis.rules.loader import load_general_rules

_SUBSTANTIVE_MIN_CHARS = 20
_PLANNING_TRANSIENT_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    asyncio.TimeoutError,
    TimeoutError,
)


def _planning_chunk_limit(runtime: PlanningRuntime) -> int:
    limits = getattr(runtime, "limits", None)
    if limits is not None:
        return int(limits.planning_chunk_inventory_limit)
    return 120


def _planning_tag_prompt_limit(runtime: PlanningRuntime) -> int:
    limits = getattr(runtime, "limits", None)
    if limits is not None:
        return int(limits.planning_chunk_tag_limit)
    return 60


def _llm_failure_detail(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        errors = exc.errors()
        if not errors:
            return str(exc)
        first = errors[0]
        loc = ".".join(str(part) for part in first.get("loc", ()))
        msg = first.get("msg", "")
        tail = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
        return f"{loc}: {msg}{tail}" if loc else f"{msg}{tail}"
    text = str(exc).strip()
    return text[:500] if text else exc.__class__.__name__


def _log_planning_failure(runtime: PlanningRuntime, *, operation: str, exc: Exception) -> None:
    inner = getattr(runtime, "runtime", None)
    if inner is None:
        return
    inner.logger.emit(
        "planning_llm_failed",
        component="planning",
        error_category=exc.__class__.__name__,
        metadata={"operation": operation, "detail": _llm_failure_detail(exc)},
    )


def _fallback_chunk_tags(state: AnalysisState) -> list[ChunkTag]:
    """Minimal per-chunk tags so fallback plans pass coverage validation."""
    tags: list[ChunkTag] = []
    for chunk in state.get("clause_chunks") or []:
        topics = ["non-substantive"]
        tags.append(
            ChunkTag(
                chunk_id=chunk.chunk_id,
                topics=topics,
                rule_ids=[],
                agent_roles=[],
                rationale=(
                    "Deterministic fallback plan: per-chunk LLM tags unavailable; "
                    "specialists must use retrieval."
                ),
            )
        )
    return tags


def _rules_catalog(rules: list) -> str:
    lines = []
    for rule in rules:
        criteria = "; ".join(rule.criteria)
        lines.append(
            f"- {rule.rule_id} ({rule.name}): agent={rule.assigned_agent.value}; "
            f"criteria={criteria}"
        )
    return "\n".join(lines)


def _chunk_inventory(state: AnalysisState, *, limit: int) -> str:
    chunks = list(state.get("clause_chunks", []))
    if not chunks:
        return "(no chunks)"
    parts: list[str] = []
    selected = (
        chunks
        if len(chunks) <= limit
        else [*chunks[: limit // 2], *chunks[-(limit - limit // 2) :]]
    )
    truncated = len(chunks) > limit
    for chunk in selected:
        preview = chunk.text.replace("\n", " ").strip()
        if len(preview) > 160:
            preview = preview[:157] + "..."
        parts.append(
            f"- {chunk.chunk_id} section={chunk.section_id} heading={chunk.heading!r}: {preview}"
        )
    if truncated:
        parts.append(
            f"... ({len(chunks) - len(selected)} additional chunks omitted from inventory; "
            "use retrieval tools for full document coverage.)"
        )
    return "\n".join(parts)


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


def build_planning_user_prompt(
    state: AnalysisState,
    *,
    replan: bool = False,
    chunk_inventory_limit: int = 120,
    chunk_tag_limit: int = 60,
) -> str:
    document = state["document"]
    rules = state.get("review_rules") or load_general_rules()
    sections = [
        f"analysis_id={state['analysis_id']}",
        f"document_id={document.document_id}",
        f"filename={document.filename}",
        f"page_count={document.page_count}",
        f"iteration={state.get('iteration', 0)}",
        f"mode={'replan' if replan else 'initial_plan'}",
        f"chunk_tag_output_limit={chunk_tag_limit}",
        "",
        "GENERAL REVIEW RULEBOOK:",
        _rules_catalog(rules),
        "",
        "CLAUSE INVENTORY:",
        _chunk_inventory(state, limit=chunk_inventory_limit),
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


def _cap_chunk_tags(tags: list[ChunkTag], limit: int) -> list[ChunkTag]:
    if len(tags) <= limit:
        return list(tags)
    return list(tags[:limit])


def _materialize_plan(
    draft: PlanDraft,
    state: AnalysisState,
    iteration: int,
    *,
    chunk_tag_limit: int = 60,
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
        chunk_tags=_cap_chunk_tags(draft.chunk_tags, chunk_tag_limit),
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


def _substantive_chunk_ids(state: AnalysisState, *, max_ids: int = 8) -> list[str]:
    chunks = state.get("clause_chunks") or []
    substantive = [c for c in chunks if len(c.text.strip()) >= _SUBSTANTIVE_MIN_CHARS]
    return [c.chunk_id for c in substantive[:max_ids]]


def create_fallback_plan(
    state: AnalysisState,
    *,
    iteration: int | None = None,
    reason: str,
) -> AnalysisPlan:
    """Deterministic plan when the Planning Agent LLM path fails or is unavailable."""
    iter_value = int(state.get("iteration", 0)) if iteration is None else iteration
    rules = state.get("review_rules") or load_general_rules()
    assignments = _fallback_mandatory_assignments(rules)
    classification = _default_classification(state["document"].document_id).model_copy(
        update={"explanation": reason}
    )
    seed_chunks = _substantive_chunk_ids(state)
    by_role: dict[SpecialistRole, list[str]] = defaultdict(list)
    for rule in rules:
        by_role[rule.assigned_agent].append(rule.rule_id)

    task_drafts: list[TaskDraft] = []
    for role in SpecialistRole:
        rule_ids = sorted(by_role.get(role, []))
        if not rule_ids:
            continue
        if role in (SpecialistRole.OBLIGATIONS, SpecialistRole.LEGAL_RISK):
            initial_chunk_ids: list[str] = []
        else:
            initial_chunk_ids = list(seed_chunks)
        task_drafts.append(
            TaskDraft(
                agent_role=role,
                rule_ids=rule_ids,
                initial_chunk_ids=initial_chunk_ids,
                objective=(
                    f"Fallback {role.value}: evaluate assigned rules using retrieval "
                    "and cite contract evidence."
                ),
            )
        )
    draft = PlanDraft(
        classification=classification,
        rule_assignments=assignments,
        chunk_tags=_fallback_chunk_tags(state),
        tasks=task_drafts,
    )
    return _materialize_plan(
        draft,
        state,
        iter_value,
        chunk_tag_limit=max(len(draft.chunk_tags), 1),
    )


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

    chunk_limit = _planning_chunk_limit(runtime)
    tag_limit = _planning_tag_prompt_limit(runtime)
    try:
        draft_llm = await runtime.structured_llm(
            operation="planning_create",
            system_prompt=PLANNING_SYSTEM_PROMPT_APPENDIX,
            user_prompt=build_planning_user_prompt(
                state,
                replan=False,
                chunk_inventory_limit=chunk_limit,
                chunk_tag_limit=tag_limit,
            ),
            response_model=PlanDraftLlm,
        )
        draft = plan_draft_from_llm(draft_llm, state["document"])
        return repair_plan(
            _materialize_plan(draft, state, iteration, chunk_tag_limit=tag_limit),
            state,
        )
    except _PLANNING_TRANSIENT_ERRORS as exc:
        _log_planning_failure(runtime, operation="planning_create", exc=exc)
        detail = _llm_failure_detail(exc)
        return create_fallback_plan(
            state,
            iteration=iteration,
            reason=(
                f"Planning LLM timed out or hit a transient error "
                f"({exc.__class__.__name__}: {detail}); using deterministic fallback plan."
            ),
        )
    except Exception as exc:
        _log_planning_failure(runtime, operation="planning_create", exc=exc)
        detail = _llm_failure_detail(exc)
        return create_fallback_plan(
            state,
            iteration=iteration,
            reason=(
                f"Planning LLM failed ({exc.__class__.__name__}: {detail}); "
                "using deterministic fallback plan."
            ),
        )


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

    chunk_limit = _planning_chunk_limit(runtime)
    tag_limit = _planning_tag_prompt_limit(runtime)
    try:
        draft_llm = await runtime.structured_llm(
            operation="planning_replan",
            system_prompt=PLANNING_SYSTEM_PROMPT_APPENDIX,
            user_prompt=build_planning_user_prompt(
                state,
                replan=True,
                chunk_inventory_limit=chunk_limit,
                chunk_tag_limit=tag_limit,
            ),
            response_model=PlanDraftLlm,
        )
        draft = plan_draft_from_llm(draft_llm, state["document"])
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
        return repair_plan(
            _materialize_plan(draft, state, iteration, chunk_tag_limit=tag_limit),
            state,
        )
    except _PLANNING_TRANSIENT_ERRORS as exc:
        _log_planning_failure(runtime, operation="planning_replan", exc=exc)
        detail = _llm_failure_detail(exc)
        reason = (
            f"Replanning LLM timed out or hit a transient error "
            f"({exc.__class__.__name__}: {detail}); using deterministic fallback tasks."
        )
        if prior is not None:
            fallback = create_fallback_plan(state, iteration=iteration, reason=reason)
            return AnalysisPlan(
                classification=prior.classification,
                rule_assignments=list(fallback.rule_assignments),
                chunk_tags=list(prior.chunk_tags) or list(fallback.chunk_tags),
                tasks=fallback.tasks,
                iteration=iteration,
            )
        return create_fallback_plan(state, iteration=iteration, reason=reason)
    except Exception as exc:
        _log_planning_failure(runtime, operation="planning_replan", exc=exc)
        detail = _llm_failure_detail(exc)
        reason = (
            f"Replanning LLM failed ({exc.__class__.__name__}: {detail}); "
            "using deterministic fallback tasks."
        )
        if prior is not None:
            fallback = create_fallback_plan(state, iteration=iteration, reason=reason)
            return AnalysisPlan(
                classification=prior.classification,
                rule_assignments=list(fallback.rule_assignments),
                chunk_tags=list(prior.chunk_tags) or list(fallback.chunk_tags),
                tasks=fallback.tasks,
                iteration=iteration,
            )
        return create_fallback_plan(state, iteration=iteration, reason=reason)