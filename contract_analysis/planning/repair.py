"""Deterministic repairs for planner output before validation."""

from __future__ import annotations

from collections import defaultdict

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisPlan,
    AnalysisTask,
    ChunkTag,
    RuleAssignment,
    SpecialistRole,
)
from contract_analysis.core.state import AnalysisState
from contract_analysis.planning.validation import NON_SUBSTANTIVE_MARKER

_NON_SUBSTANTIVE_MARKER = NON_SUBSTANTIVE_MARKER
from contract_analysis.rules.loader import load_general_rules
from contract_analysis.rules.registry import expected_agent_for_rule

_SUBSTANTIVE_MIN_CHARS = 20


def ensure_plan_rule_assignments(plan: AnalysisPlan, state: AnalysisState) -> AnalysisPlan:
    """Fill missing applicability rows so validation can proceed."""
    rules = state.get("review_rules") or load_general_rules()
    known = {a.rule_id for a in plan.rule_assignments}
    extra: list[RuleAssignment] = []
    for rule in rules:
        if rule.rule_id in known:
            continue
        extra.append(
            RuleAssignment(
                rule_id=rule.rule_id,
                applicable=True,
                applicability_reason=(
                    "Auto-repaired: planner output omitted an applicability decision."
                ),
            )
        )
    if not extra:
        return plan
    return plan.model_copy(update={"rule_assignments": [*plan.rule_assignments, *extra]})


def _roles_by_chunk(plan: AnalysisPlan) -> dict[str, set[SpecialistRole]]:
    mapping: dict[str, set[SpecialistRole]] = defaultdict(set)
    for task in plan.tasks:
        for chunk_id in task.initial_chunk_ids:
            mapping[chunk_id].add(task.agent_role)
    return mapping


def _repair_single_chunk_tag(
    tag: ChunkTag,
    *,
    chunk_text: str,
    roles_for_chunk: set[SpecialistRole],
) -> ChunkTag:
    topics_lower = {t.strip().lower() for t in tag.topics}
    if tag.agent_roles or _NON_SUBSTANTIVE_MARKER in topics_lower:
        return tag
    stripped = chunk_text.strip()
    if len(stripped) < _SUBSTANTIVE_MIN_CHARS:
        topics = list(tag.topics)
        if _NON_SUBSTANTIVE_MARKER not in topics_lower:
            topics.append(_NON_SUBSTANTIVE_MARKER)
        return tag.model_copy(
            update={
                "topics": topics,
                "rationale": (
                    f"{tag.rationale} Auto-repaired: short chunk marked non-substantive."
                ).strip(),
            }
        )
    if roles_for_chunk:
        ordered = sorted(roles_for_chunk, key=lambda role: role.value)
        return tag.model_copy(
            update={
                "agent_roles": ordered,
                "rationale": (
                    f"{tag.rationale} Auto-repaired: specialist roles inferred from tasks."
                ).strip(),
            }
        )
    topics = list(tag.topics)
    if _NON_SUBSTANTIVE_MARKER not in topics_lower:
        topics.append(_NON_SUBSTANTIVE_MARKER)
    return tag.model_copy(
        update={
            "topics": topics,
            "rationale": (
                f"{tag.rationale} Auto-repaired: no specialist assignment; retrieval applies."
            ).strip(),
        }
    )


def ensure_plan_chunk_coverage(plan: AnalysisPlan, state: AnalysisState) -> AnalysisPlan:
    """Ensure every document chunk has an accounted ChunkTag."""
    chunks = list(state.get("clause_chunks") or [])
    if not chunks:
        return plan
    chunk_by_id = {c.chunk_id: c for c in chunks}
    roles_for_chunk = _roles_by_chunk(plan)

    tags_by_id: dict[str, ChunkTag] = {}
    for tag in plan.chunk_tags:
        if tag.chunk_id not in chunk_by_id:
            continue
        tags_by_id[tag.chunk_id] = _repair_single_chunk_tag(
            tag,
            chunk_text=chunk_by_id[tag.chunk_id].text,
            roles_for_chunk=roles_for_chunk.get(tag.chunk_id, set()),
        )

    for chunk in chunks:
        if chunk.chunk_id in tags_by_id:
            continue
        cid = chunk.chunk_id
        stripped = chunk.text.strip()
        if len(stripped) < _SUBSTANTIVE_MIN_CHARS:
            tags_by_id[cid] = ChunkTag(
                chunk_id=cid,
                topics=[_NON_SUBSTANTIVE_MARKER],
                rule_ids=[],
                agent_roles=[],
                rationale=(
                    "Auto-repaired: planner omitted chunk tag (non-substantive clause)."
                ),
            )
        elif roles_for_chunk.get(cid):
            tags_by_id[cid] = ChunkTag(
                chunk_id=cid,
                topics=["coverage"],
                rule_ids=[],
                agent_roles=sorted(roles_for_chunk[cid], key=lambda role: role.value),
                rationale=(
                    "Auto-repaired: planner omitted chunk tag; roles inferred from tasks."
                ),
            )
        else:
            tags_by_id[cid] = ChunkTag(
                chunk_id=cid,
                topics=[_NON_SUBSTANTIVE_MARKER],
                rule_ids=[],
                agent_roles=[],
                rationale=(
                    "Auto-repaired: planner omitted chunk tag; specialists use retrieval."
                ),
            )

    ordered = [tags_by_id[c.chunk_id] for c in chunks if c.chunk_id in tags_by_id]
    return plan.model_copy(update={"chunk_tags": ordered})


def ensure_plan_task_coverage(plan: AnalysisPlan, state: AnalysisState) -> AnalysisPlan:
    """Add specialist tasks for applicable rules missing from the plan."""
    rules = state.get("review_rules") or load_general_rules()
    rules_by_id = {r.rule_id: r for r in rules}
    assignments = {a.rule_id: a for a in plan.rule_assignments}
    applicable = {
        rid for rid, assignment in assignments.items() if assignment.applicable
    }
    covered: set[str] = set()
    for task in plan.tasks:
        for rule_id in task.rule_ids:
            if rule_id in applicable:
                covered.add(rule_id)

    missing_rules = sorted(applicable - covered)
    if not missing_rules:
        return plan

    by_role: dict[SpecialistRole, list[str]] = defaultdict(list)
    for rule_id in missing_rules:
        if rule_id not in rules_by_id:
            continue
        try:
            role = expected_agent_for_rule(rule_id)
        except ValueError:
            continue
        by_role[role].append(rule_id)

    tasks = list(plan.tasks)
    analysis_id = state["analysis_id"]
    iteration = plan.iteration
    for role in sorted(by_role, key=lambda item: item.value):
        rule_ids = sorted(by_role[role])
        existing = next((t for t in tasks if t.agent_role == role), None)
        if existing is not None:
            merged = list(existing.rule_ids)
            for rule_id in rule_ids:
                if rule_id not in merged:
                    merged.append(rule_id)
            tasks[tasks.index(existing)] = existing.model_copy(update={"rule_ids": merged})
            continue
        task_id = stable_id(
            "task",
            analysis_id,
            role.value,
            ",".join(rule_ids),
            str(iteration),
            "repair",
        )
        tasks.append(
            AnalysisTask(
                task_id=task_id,
                agent_role=role,
                rule_ids=rule_ids,
                initial_chunk_ids=[],
                objective=(
                    f"Auto-repaired {role.value}: evaluate rules omitted from planner tasks."
                ),
                iteration=iteration,
            )
        )

    return plan.model_copy(update={"tasks": tasks})


def repair_plan(
    plan: AnalysisPlan,
    state: AnalysisState,
    *,
    include_rule_assignments: bool = True,
    include_task_coverage: bool = True,
) -> AnalysisPlan:
    """Apply deterministic planner repairs before validation."""
    if include_rule_assignments:
        plan = ensure_plan_rule_assignments(plan, state)
    plan = ensure_plan_chunk_coverage(plan, state)
    if include_task_coverage:
        plan = ensure_plan_task_coverage(plan, state)
    return plan