"""Deterministic LangGraph state reducers."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

from contract_analysis.core.identity import (
    IdentityError,
    preserve_application_owned_finding,
    preserve_classification,
    require_id,
)
from contract_analysis.core.models import (
    ContractClassification,
    Finding,
    FindingRecord,
    FindingRevision,
    HumanDecision,
    RuleAssignment,
    RuleOutcome,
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
            key = require_id(str(getattr(item, key_attr)), kind=key_attr)
            base[key] = item
        return base

    return _merge


def merge_rule_assignments(
    existing: dict[str, RuleAssignment] | None,
    update: RuleAssignment | list[RuleAssignment] | dict[str, RuleAssignment] | None,
) -> dict[str, RuleAssignment]:
    """Upsert applicability rows by rule ID. Empty reason keeps prior metadata."""
    base: dict[str, RuleAssignment] = dict(existing or {})
    if update is None:
        return base
    if isinstance(update, dict):
        items = list(update.values())
    elif isinstance(update, list):
        items = update
    else:
        items = [update]
    for item in items:
        rule_id = require_id(item.rule_id, kind="rule_id")
        prior = base.get(rule_id)
        if prior is not None and not (item.applicability_reason or "").strip():
            item = item.model_copy(
                update={"applicability_reason": prior.applicability_reason}
            )
        base[rule_id] = item
    return base


def merge_rule_outcomes(
    existing: dict[str, RuleOutcome] | None,
    update: RuleOutcome | list[RuleOutcome] | dict[str, RuleOutcome] | None,
) -> dict[str, RuleOutcome]:
    """Upsert outcomes by rule ID. Empty notes keep prior metadata."""
    base: dict[str, RuleOutcome] = dict(existing or {})
    if update is None:
        return base
    if isinstance(update, dict):
        items = list(update.values())
    elif isinstance(update, list):
        items = update
    else:
        items = [update]
    for item in items:
        rule_id = require_id(item.rule_id, kind="rule_id")
        prior = base.get(rule_id)
        if prior is not None and not (item.notes or "").strip() and prior.notes:
            item = item.model_copy(update={"notes": prior.notes})
        base[rule_id] = item
    return base


merge_tool_results = merge_by_key("tool_call_id")
merge_validation_issues = merge_by_key("issue_id")
merge_human_review_items = merge_by_key("review_id")


def _decision_equal(left: HumanDecision, right: HumanDecision) -> bool:
    return (
        left.review_id == right.review_id
        and left.decision_type == right.decision_type
        and left.selected_interpretation == right.selected_interpretation
        and left.justification == right.justification
        and left.reviewer == right.reviewer
    )


def merge_human_decisions(
    existing: dict[str, HumanDecision] | None,
    update: HumanDecision | list[HumanDecision] | dict[str, HumanDecision] | None,
) -> dict[str, HumanDecision]:
    """Merge decisions by review ID. Identical repeats are idempotent."""
    base: dict[str, HumanDecision] = dict(existing or {})
    if update is None:
        return base
    if isinstance(update, dict):
        items = list(update.values())
    elif isinstance(update, list):
        items = update
    else:
        items = [update]
    for item in items:
        require_id(item.review_id, kind="review_id")
        prior = base.get(item.review_id)
        if prior is None:
            base[item.review_id] = item
            continue
        if _decision_equal(prior, item):
            continue
        raise IdentityError(
            f"conflicting human decision for review item {item.review_id}"
        )
    return base


def merge_classification(
    existing: ContractClassification | None,
    update: ContractClassification | None,
) -> ContractClassification | None:
    """Last classification write, preserving established legal party names."""
    return preserve_classification(existing, update)


def merge_verification_results(
    existing: dict[str, VerificationResult] | None,
    update: VerificationResult | list[VerificationResult] | dict[str, VerificationResult] | None,
) -> dict[str, VerificationResult]:
    """Upsert list updates. A dict update is the complete canonical snapshot."""
    if update is None:
        return dict(existing or {})
    if isinstance(update, dict):
        snapshot: dict[str, VerificationResult] = {}
        for finding_id, item in update.items():
            key = require_id(str(finding_id), kind="finding_id")
            result_id = require_id(item.finding_id, kind="finding_id")
            if result_id != key:
                raise IdentityError("verification record key must match finding_id")
            snapshot[key] = item
        return snapshot
    if isinstance(update, list):
        items = update
    else:
        items = [update]
    for item in items:
        require_id(item.finding_id, kind="finding_id")
    return merge_by_key("finding_id")(existing, items)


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
    finding_id = require_id(finding.finding_id, kind="finding_id")
    if finding.finding_id != finding_id:
        finding = finding.model_copy(update={"finding_id": finding_id})
    record = base.get(finding.finding_id)
    if record is None:
        base[finding.finding_id] = FindingRecord(
            finding_id=finding.finding_id,
            current_revision=1,
            current=finding,
            history=[],
        )
        return
    finding = preserve_application_owned_finding(record.current, finding)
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
            require_id(finding_id, kind="finding_id")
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
