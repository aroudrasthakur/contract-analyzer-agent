"""Human decisions keep classification AMBIGUOUS and update interpretation status."""

from __future__ import annotations

from datetime import datetime, timezone

from contract_analysis.core.models import (
    DecisionType,
    FindingStatus,
    HumanResolutionStatus,
    InterpretationStatus,
)
from contract_analysis.human_review.decisions import apply_human_decision, apply_human_decisions
from contract_analysis.human_review.prepare import pending_review_items, prepare_review_items
from contract_analysis.validation.consistency import validate_review_consistency
from tests.human_review.review_fixtures import (
    contradictory_termination_state,
    unrelated_issues_state,
)


def _accept(item, interpretation: str) -> dict:
    return {
        "review_id": item.review_id,
        "decision_type": DecisionType.ACCEPT_INTERPRETATION,
        "selected_interpretation": interpretation,
        "justification": "Counsel confirmed this reading.",
        "reviewer": "reviewer-1",
        "timestamp": datetime.now(timezone.utc),
    }


def test_accept_leaves_classification_ambiguous_and_resolves_interpretation() -> None:
    state, finding_a, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    state["human_review_items"] = {item.review_id: item}
    result = apply_human_decision(state, _accept(item, item.alternative_interpretations[0]), item)
    updated = result["findings"][finding_a.finding_id].current
    assert updated.status == FindingStatus.AMBIGUOUS
    assert updated.interpretation_status == InterpretationStatus.RESOLVED
    assert updated.human_resolution == HumanResolutionStatus.ACCEPTED
    state["human_decisions"] = result["human_decisions"]
    state["findings"] = result["findings"]
    assert prepare_review_items(state) == []
    assert pending_review_items(state) == []
    issues = validate_review_consistency(state)
    assert not any(issue.requires_human_review for issue in issues)


def test_provide_interpretation_resolves_without_changing_classification() -> None:
    state, finding_a, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    state["human_review_items"] = {item.review_id: item}
    result = apply_human_decision(
        state,
        {
            "review_id": item.review_id,
            "decision_type": DecisionType.PROVIDE_INTERPRETATION,
            "selected_interpretation": "A later amendment sets notice at 45 days.",
            "justification": "Amendment 2 controls.",
            "reviewer": "reviewer-1",
        },
        item,
    )
    updated = result["findings"][finding_a.finding_id].current
    assert updated.status == FindingStatus.AMBIGUOUS
    assert updated.interpretation_status == InterpretationStatus.RESOLVED
    assert updated.human_resolution == HumanResolutionStatus.PROVIDED


def test_leave_unresolved_does_not_open_a_second_approval() -> None:
    state, finding_a, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    state["human_review_items"] = {item.review_id: item}
    result = apply_human_decision(
        state,
        {"option": 3, "reviewer": "reviewer-1", "justification": "Need the missing amendment."},
        item,
    )
    updated = result["findings"][finding_a.finding_id].current
    assert updated.status == FindingStatus.AMBIGUOUS
    assert updated.interpretation_status == InterpretationStatus.UNRESOLVED
    assert updated.human_resolution == HumanResolutionStatus.UNRESOLVED
    state["human_decisions"] = result["human_decisions"]
    state["findings"] = result["findings"]
    assert prepare_review_items(state) == []
    issues = validate_review_consistency(state)
    assert not any(issue.issue_type.value == "AMBIGUITY" and issue.requires_human_review for issue in issues)


def test_multiple_items_can_receive_different_decisions() -> None:
    state, _, _, missing = unrelated_issues_state()
    items = prepare_review_items(state)
    assert len(items) >= 2
    state["human_review_items"] = {item.review_id: item for item in items}
    first, second = items[0], items[1]
    decisions = [
        _accept(first, first.alternative_interpretations[0])
        if first.alternative_interpretations
        else {
            "review_id": first.review_id,
            "decision_type": DecisionType.LEAVE_UNRESOLVED,
            "reviewer": "reviewer-1",
        },
        {
            "review_id": second.review_id,
            "decision_type": DecisionType.LEAVE_UNRESOLVED,
            "reviewer": "reviewer-1",
        },
    ]
    result = apply_human_decisions(state, decisions)
    state["human_decisions"] = result["human_decisions"]
    state["findings"] = result["findings"]
    remaining = pending_review_items(state)
    assert remaining == []
    decided = {decision.review_id: decision.decision_type for decision in result["applied"]}
    assert decided[second.review_id] == DecisionType.LEAVE_UNRESOLVED
    if missing.finding_id in result["findings"]:
        assert result["findings"][missing.finding_id].current.human_resolution in {
            HumanResolutionStatus.ACCEPTED,
            HumanResolutionStatus.UNRESOLVED,
            HumanResolutionStatus.NOT_REQUIRED,
        }
