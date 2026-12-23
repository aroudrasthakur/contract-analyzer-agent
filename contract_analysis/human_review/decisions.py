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


class HumanDecisionValidationError(ValueError):
    """Raised when a human decision cannot be normalized."""


def _decision_payload_analysis_id(decision: HumanDecision | dict[str, Any]) -> str:
    if isinstance(decision, dict):
        return str(decision.get("analysis_id") or "").strip()
    return ""


def _item_analysis_id(review_item: HumanReviewItem) -> str:
    return package_from_review_item(review_item).analysis_id.strip()


def _assert_analysis_membership(
    *,
    state_analysis_id: str,
    review_item: HumanReviewItem,
    decision: HumanDecision | dict[str, Any],
) -> None:
    expected = (state_analysis_id or "").strip()
    item_analysis = _item_analysis_id(review_item)
    payload_analysis = _decision_payload_analysis_id(decision)
    if expected and item_analysis and item_analysis != expected:
        raise HumanDecisionValidationError(
            "Review item does not belong to this analysis."
        )
    if expected and payload_analysis and payload_analysis != expected:
        raise HumanDecisionValidationError(
            "Human decision does not belong to this analysis."
        )
    if item_analysis and payload_analysis and item_analysis != payload_analysis:
        raise HumanDecisionValidationError(
            "Human decision analysis_id does not match the review item."
        )


def _decisions_equivalent(left: HumanDecision, right: HumanDecision) -> bool:
    return (
        left.review_id == right.review_id
        and left.decision_type == right.decision_type
        and left.selected_interpretation == right.selected_interpretation
        and left.justification == right.justification
        and left.reviewer == right.reviewer
    )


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

    if not isinstance(decision, dict):
        raise HumanDecisionValidationError(
            "Human decisions must identify a review_id; list position is not accepted."
        )

    raw = dict(decision)
    if "index" in raw or "position" in raw:
        if not raw.get("review_id"):
            raise HumanDecisionValidationError(
                "Human decisions must identify a review_id; list position is not accepted."
            )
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


def _interpretation_for(decision: HumanDecision) -> InterpretationStatus:
    if decision.decision_type == DecisionType.LEAVE_UNRESOLVED:
        return InterpretationStatus.UNRESOLVED
    return InterpretationStatus.RESOLVED


def _revise_finding(
    record: FindingRecord,
    *,
    resolution: HumanResolutionStatus,
    interpretation_status: InterpretationStatus,
) -> FindingRecord:
    current = record.current
    updated = current.model_copy(
        update={
            "human_resolution": resolution,
            "interpretation_status": interpretation_status,
        }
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
        if not isinstance(decision, (HumanDecision, dict)):
            raise HumanDecisionValidationError(
                "Human decisions must identify a review_id; list position is not accepted."
            )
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
    stored_item = items.get(review_item.review_id)
    if stored_item is not None:
        if set(stored_item.related_finding_ids) != set(review_item.related_finding_ids):
            raise HumanDecisionValidationError(
                "Review item finding associations do not match the stored review item."
            )
        if set(stored_item.related_rule_ids) != set(review_item.related_rule_ids):
            raise HumanDecisionValidationError(
                "Review item rule associations do not match the stored review item."
            )
    _assert_analysis_membership(
        state_analysis_id=str(state.get("analysis_id") or ""),
        review_item=review_item,
        decision=decision,
    )
    existing = dict(state.get("human_decisions") or {})
    normalized = validate_human_decision(decision, review_item)
    prior = existing.get(review_item.review_id)
    if prior is not None:
        if _decisions_equivalent(prior, normalized):
            findings = dict(state.get("findings") or {})
            package = package_from_review_item(review_item)
            return {
                "human_decisions": existing,
                "findings": findings,
                "updated_finding_ids": [],
                "preserved_evidence": [
                    ev.model_dump(mode="json") for ev in review_item.evidence
                ],
                "source_question": package.question,
                "selected_interpretation": prior.selected_interpretation,
                "decision": prior,
            }
        raise HumanDecisionValidationError(
            f"A conflicting decision is already recorded for review item {review_item.review_id}."
        )
    existing[normalized.review_id] = normalized

    findings = dict(state.get("findings") or {})
    resolution = _resolution_for(normalized)
    interpretation_status = _interpretation_for(normalized)
    updated_findings: dict[str, FindingRecord] = {}
    missing_ids = [
        finding_id
        for finding_id in review_item.related_finding_ids
        if finding_id not in findings
    ]
    if missing_ids:
        raise HumanDecisionValidationError(
            "Review item references unknown finding identifiers: "
            + ", ".join(missing_ids)
        )
    for finding_id in review_item.related_finding_ids:
        record = findings[finding_id]
        original_status = record.current.status
        original_quotes = [ev.exact_quote for ev in record.current.evidence]
        revised = _revise_finding(
            record,
            resolution=resolution,
            interpretation_status=interpretation_status,
        )
        if revised.current.status != original_status:
            raise HumanDecisionValidationError(
                "Human decisions must not change finding classification."
            )
        if [ev.exact_quote for ev in revised.current.evidence] != original_quotes:
            raise HumanDecisionValidationError(
                "Human decisions must not alter original contract quotations."
            )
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


def decision_requires_semantic_reassessment(
    decision: HumanDecision | dict[str, Any],
    review_item: HumanReviewItem | None = None,
) -> bool:
    """Reassess only when the human supplied genuinely new material information."""
    if isinstance(decision, HumanDecision):
        decision_type = decision.decision_type
        additional = ""
        selected = decision.selected_interpretation
    elif isinstance(decision, dict):
        raw_type = decision.get("decision_type")
        if raw_type is None and decision.get("option") == 2:
            decision_type = DecisionType.PROVIDE_INTERPRETATION
        elif raw_type is None and decision.get("option") == 1:
            decision_type = DecisionType.ACCEPT_INTERPRETATION
        elif raw_type is None:
            decision_type = DecisionType.LEAVE_UNRESOLVED
        else:
            decision_type = DecisionType(str(raw_type))
        additional = str(decision.get("additional_information") or "").strip()
        selected = decision.get("selected_interpretation")
    else:
        return False
    if decision_type == DecisionType.LEAVE_UNRESOLVED:
        return False
    if additional:
        return True
    if decision_type == DecisionType.PROVIDE_INTERPRETATION:
        listed = list(review_item.alternative_interpretations) if review_item is not None else []
        return str(selected or "").strip() not in listed
    return False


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
