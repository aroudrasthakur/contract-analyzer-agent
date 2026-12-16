"""Deterministic LangGraph state reducers."""

from __future__ import annotations

from typing import Any, Callable, Sequence, TypeVar

from contract_analysis.core.models import (
    ExecutionBudget,
    Finding,
    FindingRecord,
    FindingRevision,
    VerificationResult,
    finding_payload_equal,
)

T = TypeVar("T")


def merge_by_key(
    key_attr: str,
) -> Callable[[dict[str, T] | None, T | list[T] | dict[str, T] | None], dict[str, T]]:
    """Build a reducer that merges pydantic models into a dict keyed by ``key_attr``."""

    def _merge(
        existing: dict[str, T] | None,
        update: T | list[T] | dict[str, T] | None,
    ) -> dict[str, T]:
        base: dict[str, T] = dict(existing or {})
        if update is None:
            return base
        if isinstance(update, dict):
            items = list(update.values())
        elif isinstance(update, list):
            items = update
        else:
            items = [update]
        for item in items:
            key = str(getattr(item, key_attr))
            base[key] = item
        return base

    return _merge


merge_rule_assignments = merge_by_key("rule_id")
merge_chunk_tags = merge_by_key("chunk_id")
merge_validation_issues = merge_by_key("issue_id")
merge_human_review_items = merge_by_key("review_id")
merge_human_decisions = merge_by_key("review_id")


def merge_verification_results(
    existing: dict[str, VerificationResult] | None,
    update: VerificationResult | list[VerificationResult] | dict[str, VerificationResult] | None,
) -> dict[str, VerificationResult]:
    return merge_by_key("finding_id")(existing, update)


def _normalize_findings_update(
    update: Finding | list[Finding] | dict[str, FindingRecord] | None,
) -> list[Finding]:
    if update is None:
        return []
    if isinstance(update, dict):
        return [record.current for record in update.values()]
    if isinstance(update, Finding):
        return [update]
    return list(update)


def _apply_finding_merge(
    base: dict[str, FindingRecord],
    finding: Finding,
) -> None:
    record = base.get(finding.finding_id)
    if record is None:
        base[finding.finding_id] = FindingRecord(
            finding_id=finding.finding_id,
            current_revision=1,
            current=finding,
            history=[],
        )
        return
    if finding_payload_equal(record.current, finding):
        return
    history = list(record.history)
    history.append(
        FindingRevision(revision=record.current_revision, finding=record.current)
    )
    base[finding.finding_id] = FindingRecord(
        finding_id=finding.finding_id,
        current_revision=record.current_revision + 1,
        current=finding,
        history=history,
    )


def merge_findings(
    existing: dict[str, FindingRecord] | None,
    update: Finding | list[Finding] | dict[str, FindingRecord] | None,
) -> dict[str, FindingRecord]:
    """Merge findings by stable ID with revision history."""
    base: dict[str, FindingRecord] = dict(existing or {})
    if isinstance(update, dict):
        for finding_id, record in sorted(update.items()):
            if finding_id != record.finding_id:
                raise ValueError("finding record key must match finding_id")
            base[finding_id] = record
        return base

    findings = _normalize_findings_update(update)
    ordered = sorted(findings, key=lambda f: (f.finding_id, f.task_id))
    for finding in ordered:
        _apply_finding_merge(base, finding)
    return base


def union_sorted(
    existing: Sequence[str] | None,
    update: str | Sequence[str] | None,
) -> list[str]:
    merged = set(existing or [])
    if update is None:
        return sorted(merged)
    if isinstance(update, str):
        merged.add(update)
    else:
        merged.update(update)
    return sorted(merged)


def append_unique(
    existing: list[str] | None,
    update: str | list[str] | None,
) -> list[str]:
    base = list(existing or [])
    seen = set(base)
    if update is None:
        return base
    messages = [update] if isinstance(update, str) else list(update)
    for message in messages:
        if message not in seen:
            base.append(message)
            seen.add(message)
    return base


def _max_dict_values(
    left: dict[str, int],
    right: dict[str, int],
) -> dict[str, int]:
    keys = set(left) | set(right)
    return {key: max(left.get(key, 0), right.get(key, 0)) for key in keys}


def merge_budget(
    existing: ExecutionBudget | None,
    update: ExecutionBudget | None,
) -> ExecutionBudget:
    """Commutative merge using field-wise max for monotonic counters."""
    if existing is None and update is None:
        return ExecutionBudget()
    if existing is None:
        return update  # type: ignore[return-value]
    if update is None:
        return existing

    left = existing.model_dump()
    right = update.model_dump()
    merged: dict[str, Any] = {}
    for field in ExecutionBudget.model_fields:
        if field == "retrieval_calls_by_task":
            merged[field] = _max_dict_values(
                left.get(field, {}),
                right.get(field, {}),
            )
        elif field == "termination_reason":
            merged[field] = left.get(field) or right.get(field)
        elif field == "active_processing_seconds":
            merged[field] = max(
                float(left.get(field, 0.0)),
                float(right.get(field, 0.0)),
            )
        else:
            merged[field] = max(int(left.get(field, 0)), int(right.get(field, 0)))
    return ExecutionBudget.model_validate(merged)


def replace_value(existing: Any, update: Any) -> Any:
    """Last-write reducer for sequential nodes."""
    return update if update is not None else existing


def merge_task_outcomes(
    existing: dict[str, str] | None,
    update: dict[str, str] | str | None,
) -> dict[str, str]:
    base = dict(existing or {})
    if update is None:
        return base
    if isinstance(update, str):
        raise ValueError("task outcome update must be a dict")
    base.update(update)
    return base