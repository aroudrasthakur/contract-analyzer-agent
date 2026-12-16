"""Normalize and validate human review decisions."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from contract_analysis.core.models import (
    DecisionType,
    HumanDecision,
    HumanReviewItem,
)


class HumanDecisionValidationError(ValueError):
    """Raised when a human decision cannot be normalized."""


def validate_human_decision(
    decision: HumanDecision | dict[str, Any],
    review_item: HumanReviewItem,
) -> HumanDecision:
    """
  Validate resume input for a review item.

  ``decision`` may be a partially-filled dict from the CLI; required fields are
  checked and normalized into HumanDecision.
    """
    if isinstance(decision, HumanDecision):
        if decision.review_id != review_item.review_id:
            raise HumanDecisionValidationError(
                f"Decision review_id {decision.review_id!r} does not match "
                f"item {review_item.review_id!r}."
            )
        return decision

    raw = dict(decision)
    review_id = raw.get("review_id", review_item.review_id)
    if review_id != review_item.review_id:
        raise HumanDecisionValidationError("review_id must match the review package.")

    decision_type_raw = raw.get("decision_type")
    if decision_type_raw is None:
        option = raw.get("option")
        if option == 1:
            if not review_item.alternative_interpretations:
                raise HumanDecisionValidationError(
                    "Option 1 requires at least one listed interpretation."
                )
            decision_type = DecisionType.ACCEPT_INTERPRETATION
            selected = raw.get("selected_interpretation") or review_item.alternative_interpretations[0]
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
        return HumanDecision(
            review_id=review_id,
            decision_type=decision_type,
            selected_interpretation=selected if decision_type != DecisionType.LEAVE_UNRESOLVED else None,
            justification=justification,
            reviewer=reviewer,
            timestamp=timestamp,
        )
    except ValidationError as exc:
        raise HumanDecisionValidationError(str(exc)) from exc