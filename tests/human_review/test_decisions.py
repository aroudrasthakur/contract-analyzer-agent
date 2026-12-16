from __future__ import annotations

from datetime import datetime, timezone

import pytest

from contract_analysis.core.models import DecisionType
from contract_analysis.human_review import HumanDecisionValidationError, validate_human_decision
from tests.human_review.conftest import ambiguous_state


def test_validate_human_decision_accepts_listed_interpretation() -> None:
    state, _, _ = ambiguous_state()
    from contract_analysis.human_review import prepare_review_items

    item = prepare_review_items(state)[0]
    decision = validate_human_decision(
        {
            "option": 1,
            "selected_interpretation": item.alternative_interpretations[0],
            "justification": "Business prefers email notice.",
            "reviewer": "analyst@example.com",
        },
        item,
    )
    assert decision.decision_type == DecisionType.ACCEPT_INTERPRETATION


def test_validate_human_decision_requires_justification_for_accept() -> None:
    state, _, _ = ambiguous_state()
    from contract_analysis.human_review import prepare_review_items

    item = prepare_review_items(state)[0]
    with pytest.raises(HumanDecisionValidationError):
        validate_human_decision(
            {
                "decision_type": DecisionType.ACCEPT_INTERPRETATION,
                "selected_interpretation": item.alternative_interpretations[0],
                "justification": " ",
                "reviewer": "analyst",
                "timestamp": datetime.now(timezone.utc),
            },
            item,
        )


def test_leave_unresolved_allowed() -> None:
    state, _, _ = ambiguous_state()
    from contract_analysis.human_review import prepare_review_items

    item = prepare_review_items(state)[0]
    decision = validate_human_decision(
        {"option": 3, "reviewer": "analyst", "justification": "Need counsel input."},
        item,
    )
    assert decision.decision_type == DecisionType.LEAVE_UNRESOLVED
    assert decision.selected_interpretation is None