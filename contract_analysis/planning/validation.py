"""Deterministic validation for analysis plans."""

from __future__ import annotations

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisPlan,
    IssueType,
    SpecialistRole,
    ValidationIssue,
)
from contract_analysis.core.state import AnalysisState
from contract_analysis.rules.registry import (
    MANDATORY_RULE_IDS,
    expected_agent_for_rule,
)
from contract_analysis.rules.loader import load_general_rules

NON_SUBSTANTIVE_MARKER = "non-substantive"
_NON_SUBSTANTIVE_MARKER = NON_SUBSTANTIVE_MARKER


def _issue(
    issue_type: IssueType,
    explanation: str,
    *,
    rule_id: str | None = None,
    related_chunk_ids: list[str] | None = None,
    suggested_followup: str = "",
) -> ValidationIssue:
    key = issue_type.value, rule_id or "", explanation[:120]
    return ValidationIssue(
        issue_id=stable_id("issue", *key),
        finding_id=None,
        rule_id=rule_id,
        issue_type=issue_type,
        explanation=explanation,
        related_chunk_ids=related_chunk_ids or [],
        suggested_followup=suggested_followup,
        requires_human_review=issue_type == IssueType.AMBIGUITY,
    )


def _chunk_accounted(topics: list[str], agent_roles: list[SpecialistRole]) -> bool:
    if agent_roles:
        return True
    lowered = {t.strip().lower() for t in topics}
    return _NON_SUBSTANTIVE_MARKER in lowered


def validate_plan(plan: AnalysisPlan, state: AnalysisState) -> list[ValidationIssue]:
    """Validate planner output before specialist dispatch."""
    issues: list[ValidationIssue] = []
    rules = state.get("review_rules") or load_general_rules()
    expected_rule_ids = {r.rule_id for r in rules}
    chunk_ids = {c.chunk_id for c in state.get("clause_chunks", [])}

    assignments = {a.rule_id: a for a in plan.rule_assignments}
    for rule_id in sorted(expected_rule_ids):
        if rule_id not in assignments:
            issues.append(
                _issue(
                    IssueType.INVALID_APPLICABILITY,
                    f"Missing applicability decision for rule {rule_id}.",
                    rule_id=rule_id,
                )
            )

    for rule_id in sorted(assignments):
        if rule_id not in expected_rule_ids:
            issues.append(
                _issue(
                    IssueType.INVALID_APPLICABILITY,
                    f"Unknown rule_id in plan: {rule_id}.",
                    rule_id=rule_id,
                )
            )

    for rule_id in MANDATORY_RULE_IDS:
        assignment = assignments.get(rule_id)
        if assignment is None:
            continue
        if not assignment.applicable:
            issues.append(
                _issue(
                    IssueType.INVALID_APPLICABILITY,
                    f"Mandatory rule {rule_id} cannot be marked not applicable.",
                    rule_id=rule_id,
                )
            )

    applicable_rules: set[str] = set()
    for rule_id, assignment in assignments.items():
        if not assignment.applicable:
            reason = assignment.applicability_reason.strip()
            if not reason:
                issues.append(
                    _issue(
                        IssueType.INVALID_APPLICABILITY,
                        f"Excluded rule {rule_id} lacks applicability justification.",
                        rule_id=rule_id,
                    )
                )
        else:
            applicable_rules.add(rule_id)

    tagged_rules: set[str] = set()
    for tag in plan.chunk_tags:
        if tag.chunk_id not in chunk_ids:
            issues.append(
                _issue(
                    IssueType.MISSING_CHUNK_COVERAGE,
                    f"Chunk tag references unknown chunk_id {tag.chunk_id!r}.",
                    related_chunk_ids=[tag.chunk_id],
                )
            )
        tagged_rules.update(tag.rule_ids)
        for rid in tag.rule_ids:
            if rid not in expected_rule_ids:
                issues.append(
                    _issue(
                        IssueType.INVALID_APPLICABILITY,
                        f"Chunk tag for {tag.chunk_id} references unknown rule {rid}.",
                        rule_id=rid,
                        related_chunk_ids=[tag.chunk_id],
                    )
                )

    for chunk_id in sorted(chunk_ids):
        tag = next((t for t in plan.chunk_tags if t.chunk_id == chunk_id), None)
        if tag is None:
            issues.append(
                _issue(
                    IssueType.MISSING_CHUNK_COVERAGE,
                    f"No ChunkTag for substantive chunk {chunk_id}.",
                    related_chunk_ids=[chunk_id],
                )
            )
            continue
        if not _chunk_accounted(tag.topics, tag.agent_roles):
            issues.append(
                _issue(
                    IssueType.MISSING_CHUNK_COVERAGE,
                    f"Chunk {chunk_id} is not assigned to a specialist or marked non-substantive.",
                    related_chunk_ids=[chunk_id],
                )
            )

    task_rule_coverage: dict[str, set[SpecialistRole]] = {}
    seen_task_ids: set[str] = set()
    budget = state.get("execution_budget")
    budget_blocked = bool(budget and budget.termination_reason)

    for task in plan.tasks:
        if task.task_id in seen_task_ids:
            issues.append(
                _issue(
                    IssueType.INCOMPLETE_ANALYSIS,
                    f"Duplicate task_id {task.task_id!r}.",
                )
            )
        seen_task_ids.add(task.task_id)

        if task.agent_role not in SpecialistRole:
            issues.append(
                _issue(
                    IssueType.INCOMPLETE_ANALYSIS,
                    f"Task {task.task_id} uses unregistered agent role {task.agent_role!r}.",
                )
            )

        for chunk_id in task.initial_chunk_ids:
            if chunk_id not in chunk_ids:
                issues.append(
                    _issue(
                        IssueType.MISSING_CHUNK_COVERAGE,
                        f"Task {task.task_id} references unknown chunk {chunk_id!r}.",
                        related_chunk_ids=[chunk_id],
                    )
                )

        for rule_id in task.rule_ids:
            if rule_id not in expected_rule_ids:
                issues.append(
                    _issue(
                        IssueType.INVALID_APPLICABILITY,
                        f"Task {task.task_id} references unknown rule {rule_id}.",
                        rule_id=rule_id,
                    )
                )
                continue
            try:
                expected_role = expected_agent_for_rule(rule_id)
            except ValueError:
                continue
            if expected_role != task.agent_role:
                issues.append(
                    _issue(
                        IssueType.INVALID_APPLICABILITY,
                        f"Task {task.task_id} assigns {rule_id} to {task.agent_role} "
                        f"but registry requires {expected_role}.",
                        rule_id=rule_id,
                    )
                )
            task_rule_coverage.setdefault(rule_id, set()).add(task.agent_role)

        if task.iteration > 0 and not (
            task.validation_feedback.strip() or task.previous_finding_ids
        ):
            issues.append(
                _issue(
                    IssueType.INCOMPLETE_ANALYSIS,
                    f"Retry task {task.task_id} must include validation feedback or "
                    "prior finding references.",
                )
            )

        if budget_blocked:
            issues.append(
                _issue(
                    IssueType.BUDGET_EXHAUSTED,
                    f"Task {task.task_id} cannot dispatch because execution budget "
                    f"is unavailable ({budget.termination_reason}).",
                )
            )

    for rule_id in sorted(applicable_rules):
        roles = task_rule_coverage.get(rule_id, set())
        if not roles:
            issues.append(
                _issue(
                    IssueType.MISSING_RULE_EVALUATION,
                    f"Applicable rule {rule_id} has no specialist task assignment.",
                    rule_id=rule_id,
                    suggested_followup=f"Add a task for {expected_agent_for_rule(rule_id)}.",
                )
            )

    return issues