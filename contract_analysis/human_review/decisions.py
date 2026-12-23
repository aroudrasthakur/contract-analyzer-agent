"""Normalize, validate, and apply human review decisions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from contract_analysis.core.models import (
    DecisionType,
    FindingRecord,
    FindingRevision,
    HumanDecision,
    HumanResolutionStatus,
    HumanReviewItem,
    InterpretationStatus,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.human_review.package import package_from_review_item
from contract_analysis.validation.interpretation import apply_interpretation_status


class HumanDecisionValidationError(ValueError):
    """Raised when a human decision cannot be normalized."""


def validate_human_decision(
    decision: HumanDecision | dict[str, Any],
    review_item: HumanReviewItem,
) -> HumanDecision:
    """
    Validate resume input for a review item.

    ``decision`` may be a partially-filled dict from the CLI; required fields are
    checked and normalized into HumanDecision. Cited contract text is not altered.
    """
    if isinstance(decision, HumanDecision):
        if decision.review_id != review_item.review_id:
            raise HumanDecisionValidationError(
                f"Decision review_id {decision.review_id!r} does not match "
                f"item {review_item.review_id!r}."
            )
        _assert_decision_matches_item(decision, review_item)
        return decision

    raw = dict(decision)
    review_id = raw.get("review_id", review_item.review_id)
    if review_id != review_item.review_id:
        raise HumanDecisionValidationError("review_id must match the review package.")

    finding_id = raw.get("finding_id")
    if finding_id and finding_id not in review_item.related_finding_ids:
        raise HumanDecisionValidationError(
            "Decision cannot be applied to a finding that is not on this review item."
        )

    decision_type_raw = raw.get("decision_type")
    if decision_type_raw is None:
        option = raw.get("option")
        if option == 1:
            if not review_item.alternative_interpretations:
                raise HumanDecisionValidationError(
                    "Option 1 requires at least one listed interpretation."
                )
            decision_type = DecisionType.ACCEPT_INTERPRETATION
            selected = (
                raw.get("selected_interpretation")
                or review_item.alternative_interpretations[0]
            )
        elif option == 2:
            decision_type = DecisionType.PROVIDE_INTERPRETATION
            selected = raw.get("selected_interpretation")
        elif option == 3:
            decision_type = DecisionType.LEAVE_UNRESOLVED
            selected = None
        else:
            raise HumanDecisionValidationError(
                "Provide decision_type or option (1=accept, 2=provide, 3=leave unresolved)."
            )
    else:
        decision_type = DecisionType(str(decision_type_raw))
        selected = raw.get("selected_interpretation")

    justification = str(raw.get("justification", "")).strip()
    additional = str(raw.get("additional_information", "") or "").strip()
    if additional:
        if justification:
            justification = f"{justification}\nAdditional information: {additional}"
        else:
            justification = f"Additional information: {additional}"
    if decision_type in (
        DecisionType.ACCEPT_INTERPRETATION,
        DecisionType.PROVIDE_INTERPRETATION,
    ):
        if not justification:
            raise HumanDecisionValidationError(
                "Justification is required when accepting or supplying an interpretation."
            )
    if not justification and decision_type == DecisionType.LEAVE_UNRESOLVED:
        justification = "Left unresolved for further clarification."

    reviewer = str(raw.get("reviewer", "")).strip()
    if not reviewer:
        raise HumanDecisionValidationError("reviewer identifier is required.")

    if decision_type == DecisionType.ACCEPT_INTERPRETATION:
        if not selected or not str(selected).strip():
            raise HumanDecisionValidationError(
                "ACCEPT_INTERPRETATION requires selected_interpretation."
            )
        if selected not in review_item.alternative_interpretations:
            raise HumanDecisionValidationError(
                "Accepted interpretation must be one of the listed alternatives."
            )

    ts = raw.get("timestamp")
    if ts is None:
        timestamp = datetime.now(timezone.utc)
    elif isinstance(ts, datetime):
        timestamp = ts
    else:
        timestamp = datetime.fromisoformat(str(ts))

    try:
        normalized = HumanDecision(
            review_id=review_id,
            decision_type=decision_type,
            selected_interpretation=selected
            if decision_type != DecisionType.LEAVE_UNRESOLVED
            else None,
            justification=justification,
            reviewer=reviewer,
            timestamp=timestamp,
        )
    except ValidationError as exc:
        raise HumanDecisionValidationError(str(exc)) from exc
    _assert_decision_matches_item(normalized, review_item)
    return normalized


def _assert_decision_matches_item(
    decision: HumanDecision, review_item: HumanReviewItem
) -> None:
    if decision.decision_type == DecisionType.ACCEPT_INTERPRETATION:
        selected = decision.selected_interpretation
        if not selected or selected not in review_item.alternative_interpretations:
            raise HumanDecisionValidationError(
                "Accepted interpretation must be one of the listed alternatives."
            )


def _resolution_for(decision: HumanDecision) -> HumanResolutionStatus:
    if decision.decision_type == DecisionType.ACCEPT_INTERPRETATION:
        return HumanResolutionStatus.ACCEPTED
    if decision.decision_type == DecisionType.PROVIDE_INTERPRETATION:
        return HumanResolutionStatus.PROVIDED
    return HumanResolutionStatus.UNRESOLVED


def _revise_finding(
    record: FindingRecord,
    *,
    resolution: HumanResolutionStatus,
) -> FindingRecord:
    current = record.current
    interpretation = (
        InterpretationStatus.RESOLVED
        if resolution in {HumanResolutionStatus.ACCEPTED, HumanResolutionStatus.PROVIDED}
        else InterpretationStatus.UNRESOLVED
        if resolution == HumanResolutionStatus.UNRESOLVED
        else current.interpretation_status
    )
    updated = apply_interpretation_status(
        current.model_copy(
            update={
                "human_resolution": resolution,
                "interpretation_status": interpretation,
            }
        )
    )
    history = list(record.history)
    history.append(
        FindingRevision(
            revision=record.current_revision,
            finding=current,
            recorded_at=datetime.now(timezone.utc),
        )
    )
    return FindingRecord(
        finding_id=record.finding_id,
        current_revision=record.current_revision + 1,
        current=updated,
        history=history,
    )


def apply_human_decision(
    state: ReviewState,
    decision: HumanDecision | dict[str, Any],
    review_item: HumanReviewItem | None = None,
) -> dict[str, Any]:
    """
    Apply one validated decision.

    Original finding evidence is preserved. The human interpretation is recorded
    on the decision and on finding.human_resolution only.
    """
    items = dict(state.get("human_review_items") or {})
    if review_item is None:
        review_id = (
            decision.review_id
            if isinstance(decision, HumanDecision)
            else str(decision.get("review_id") or "")
        )
        review_item = items.get(review_id)
        if review_item is None:
            raise HumanDecisionValidationError(
                "No pending review item matches this decision."
            )
    existing = dict(state.get("human_decisions") or {})
    if review_item.review_id in existing:
        raise HumanDecisionValidationError(
            f"A decision is already recorded for review item {review_item.review_id}."
        )
    normalized = validate_human_decision(decision, review_item)
    existing[normalized.review_id] = normalized

    findings = dict(state.get("findings") or {})
    resolution = _resolution_for(normalized)
    updated_findings: dict[str, FindingRecord] = {}
    for finding_id in review_item.related_finding_ids:
        record = findings.get(finding_id)
        if record is None:
            continue
        revised = _revise_finding(record, resolution=resolution)
        findings[finding_id] = revised
        updated_findings[finding_id] = revised

    package = package_from_review_item(review_item)
    return {
        "human_decisions": existing,
        "findings": findings,
        "updated_finding_ids": sorted(updated_findings),
        "preserved_evidence": [ev.model_dump(mode="json") for ev in review_item.evidence],
        "source_question": package.question,
        "selected_interpretation": normalized.selected_interpretation,
        "decision": normalized,
    }


def apply_human_decisions(
    state: ReviewState,
    decisions: list[HumanDecision | dict[str, Any]],
) -> dict[str, Any]:
    """Apply several decisions in review_id order, rejecting duplicates."""
    working: dict[str, Any] = dict(state)
    applied: list[HumanDecision] = []
    for raw in decisions:
        result = apply_human_decision(working, raw)
        working["human_decisions"] = result["human_decisions"]
        working["findings"] = result["findings"]
        applied.append(result["decision"])
    return {
        "human_decisions": working.get("human_decisions") or {},
        "findings": working.get("findings") or {},
        "applied": applied,
    }


def decision_source_context(
    review_item: HumanReviewItem,
    decision: HumanDecision,
) -> dict[str, Any]:
    """Distinguish original contract evidence from the human interpretation."""
    package = package_from_review_item(review_item)
    return {
        "review_id": review_item.review_id,
        "original_explanation": review_item.explanation,
        "original_evidence": [ev.model_dump(mode="json") for ev in review_item.evidence],
        "listed_interpretations": list(review_item.alternative_interpretations),
        "question": package.question,
        "decision_type": decision.decision_type.value,
        "human_interpretation": decision.selected_interpretation,
        "justification": decision.justification,
        "resolution_status": _resolution_for(decision).value,
    }
