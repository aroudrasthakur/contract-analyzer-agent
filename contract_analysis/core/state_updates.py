"""Atomic canonical review-state updates."""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.identity import (
    IdentityError,
    finding_substantively_changed,
    require_id,
)
from contract_analysis.core.models import (
    ContractClassification,
    Finding,
    FindingRecord,
    RuleAssignment,
    RuleOutcome,
    VerificationResult,
    current_semantic_verification,
)
from contract_analysis.core.reducers import (
    merge_classification,
    merge_findings,
    merge_rule_assignments,
    merge_rule_outcomes,
    merge_verification_results,
)
from contract_analysis.core.state import ReviewState


class StateUpdateError(ValueError):
    """Raised when a correction cannot be committed without corrupting state."""


def _as_list(update: Any) -> list[Any]:
    if update is None:
        return []
    if isinstance(update, dict):
        return list(update.values())
    if isinstance(update, list):
        return list(update)
    return [update]


def _finding_ids_after_merge(
    existing: Mapping[str, FindingRecord],
    incoming: list[Finding],
) -> set[str]:
    ids = set(existing)
    ids.update(item.finding_id for item in incoming)
    return ids


def _validate_references(
    *,
    known_findings: set[str],
    outcomes: list[RuleOutcome],
    verification: list[VerificationResult],
) -> None:
    for outcome in outcomes:
        require_id(outcome.rule_id, kind="rule_id")
        for finding_id in outcome.finding_ids:
            if finding_id not in known_findings:
                raise StateUpdateError(
                    f"rule outcome {outcome.rule_id} references unknown finding {finding_id}"
                )
    seen: set[str] = set()
    for result in verification:
        finding_id = require_id(result.finding_id, kind="finding_id")
        if finding_id in seen:
            raise StateUpdateError(f"duplicate verification for {finding_id}")
        seen.add(finding_id)
        if finding_id not in known_findings:
            raise StateUpdateError(
                f"verification references unknown finding {finding_id}"
            )


def _sync_verification_mirrors(
    findings: dict[str, FindingRecord],
    verification: dict[str, VerificationResult],
) -> dict[str, FindingRecord]:
    synced: dict[str, FindingRecord] = {}
    for finding_id, record in findings.items():
        verdict = current_semantic_verification(record.current, verification)
        if verdict != record.current.verification_status:
            synced[finding_id] = record.model_copy(
                update={
                    "current": record.current.model_copy(
                        update={"verification_status": verdict}
                    )
                }
            )
        else:
            synced[finding_id] = record
    return synced


def apply_canonical_review_update(
    state: ReviewState,
    *,
    findings: list[Finding] | dict[str, FindingRecord] | None = None,
    classification: ContractClassification | None = None,
    rule_applicability: list[RuleAssignment] | dict[str, RuleAssignment] | None = None,
    rule_outcomes: list[RuleOutcome] | dict[str, RuleOutcome] | None = None,
    verification_results: list[VerificationResult]
    | dict[str, VerificationResult]
    | None = None,
) -> dict[str, Any]:
    """
    Validate identities, then merge a correction into canonical state.

    Omitted records are preserved. A failed update raises before any caller
    needs to write partial results. The input ``state`` is not mutated.
    """
    existing_findings = dict(state.get("findings") or {})
    existing_verification = dict(state.get("verification_results") or {})
    incoming_findings = [
        item.current if isinstance(item, FindingRecord) else item
        for item in _as_list(findings)
    ]
    incoming_outcomes = [
        item if isinstance(item, RuleOutcome) else item
        for item in _as_list(rule_outcomes)
    ]
    incoming_verification = [
        item if isinstance(item, VerificationResult) else item
        for item in _as_list(verification_results)
    ]
    incoming_applicability = _as_list(rule_applicability)

    try:
        if incoming_findings:
            seen: set[str] = set()
            for finding in incoming_findings:
                finding_id = require_id(finding.finding_id, kind="finding_id")
                if finding_id in seen:
                    raise IdentityError(f"duplicate finding_id {finding_id}")
                seen.add(finding_id)
        seen_rules: set[str] = set()
        for item in incoming_applicability:
            rule_id = require_id(item.rule_id, kind="rule_id")
            if rule_id in seen_rules:
                raise IdentityError(f"duplicate rule_id {rule_id}")
            seen_rules.add(rule_id)
        seen_outcomes: set[str] = set()
        for item in incoming_outcomes:
            rule_id = require_id(item.rule_id, kind="rule_id")
            if rule_id in seen_outcomes:
                raise IdentityError(f"duplicate rule_id {rule_id}")
            seen_outcomes.add(rule_id)
        known = _finding_ids_after_merge(existing_findings, incoming_findings)
        _validate_references(
            known_findings=known,
            outcomes=incoming_outcomes,
            verification=incoming_verification,
        )
        merged_findings = merge_findings(existing_findings, findings)
        merged_applicability = merge_rule_assignments(
            dict(state.get("rule_applicability") or {}),
            incoming_applicability or None,
        )
        merged_outcomes = merge_rule_outcomes(
            dict(state.get("rule_outcomes") or {}),
            incoming_outcomes or None,
        )
        merged_verification = merge_verification_results(
            existing_verification,
            incoming_verification or None,
        )
        supplied_verification = {item.finding_id for item in incoming_verification}
        for finding in incoming_findings:
            prior = existing_findings.get(finding.finding_id)
            if prior is None:
                continue
            merged_record = merged_findings[finding.finding_id]
            if not finding_substantively_changed(prior.current, merged_record.current):
                continue
            if finding.finding_id in supplied_verification:
                continue
            merged_verification.pop(finding.finding_id, None)
            merged_findings[finding.finding_id] = merged_record.model_copy(
                update={
                    "current": merged_record.current.model_copy(
                        update={"verification_status": None}
                    )
                }
            )
        merged_findings = _sync_verification_mirrors(
            merged_findings, merged_verification
        )
        merged_classification = merge_classification(
            state.get("classification"), classification
        )
    except (IdentityError, ValueError) as exc:
        raise StateUpdateError(str(exc)) from exc

    return {
        "findings": merged_findings,
        "classification": merged_classification,
        "rule_applicability": merged_applicability,
        "rule_outcomes": merged_outcomes,
        "verification_results": merged_verification,
    }
