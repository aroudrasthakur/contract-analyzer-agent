"""Deterministic LangGraph state reducers."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from contract_analysis.core.models import (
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
merge_rule_outcomes = merge_by_key("rule_id")
merge_tool_results = merge_by_key("tool_call_id")
merge_validation_issues = merge_by_key("issue_id")
merge_human_review_items = merge_by_key("review_id")
merge_human_decisions = merge_by_key("review_id")


def merge_verification_results(
    existing: dict[str, VerificationResult] | None,
    update: VerificationResult | list[VerificationResult] | dict[str, VerificationResult | None] | None,
) -> dict[str, VerificationResult]:
    """Merge verification results by finding_id. A None value drops a stale result."""
    base: dict[str, VerificationResult] = dict(existing or {})
    if update is None:
        return base
    if isinstance(update, dict):
        items = list(update.items())
        for finding_id, item in items:
            if item is None:
                base.pop(str(finding_id), None)
            else:
                base[str(item.finding_id)] = item
        return base
    if isinstance(update, list):
        rows = update
    else:
        rows = [update]
    for item in rows:
        base[str(item.finding_id)] = item
    return base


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


def replace_value(existing: Any, update: Any) -> Any:
    """Last-write reducer for sequential nodes."""
    return update if update is not None else existing
