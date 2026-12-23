"""Phase 2B regression tests for human-review identity and decisions."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from contract_analysis.core.models import (
    DecisionType,
    FindingStatus,
    HumanResolutionStatus,
    InterpretationStatus,
)
from contract_analysis.core.reducers import merge_findings
from contract_analysis.human_review import (
    HumanDecisionValidationError,
    apply_human_decision,
    apply_human_decisions,
    package_from_review_item,
    pending_review_items,
    prepare_review_items,
)
from tests.human_review.review_fixtures import (
    contradictory_termination_state,
    unrelated_issues_state,
)
from tests.validation.conftest import record_for


def _store_items(state):
    items = prepare_review_items(state)
    state["human_review_items"] = {item.review_id: item for item in items}
    return items


def test_review_ids_stable_after_title_and_evidence_revision() -> None:
    state, finding_a, finding_b = contradictory_termination_state()
    first = prepare_review_items(state)
    state["human_review_items"] = {item.review_id: item for item in first}
    revised = finding_a.model_copy(update={"title": "Updated termination heading"})
    state["findings"][finding_a.finding_id] = record_for(revised)
    second = prepare_review_items(state)
    assert {item.review_id for item in first} == {item.review_id for item in second}
    package = package_from_review_item(second[0])
    assert package.analysis_id == "review-notice"
    assert finding_a.finding_id in second[0].related_finding_ids
    assert finding_b.finding_id in second[0].related_finding_ids
    assert package.question


def test_incorrect_review_item_associations_are_rejected() -> None:
    state, _, _ = contradictory_termination_state()
    item = _store_items(state)[0]
    tampered = item.model_copy(update={"related_finding_ids": ["f_unrelated"]})
    with pytest.raises(HumanDecisionValidationError, match="finding associations"):
        apply_human_decision(
            state,
            {
                "review_id": item.review_id,
                "decision_type": DecisionType.LEAVE_UNRESOLVED,
                "justification": "Wrong association.",
                "reviewer": "reviewer-1",
            },
            tampered,
        )


def test_cross_analysis_human_decisions_are_rejected() -> None:
    state, _, _ = contradictory_termination_state()
    item = _store_items(state)[0]
    other, _, _ = contradictory_termination_state()
    other["analysis_id"] = "other-analysis"
    other["human_review_items"] = {item.review_id: item}
    other["findings"] = state["findings"]
    with pytest.raises(HumanDecisionValidationError, match="does not belong"):
        apply_human_decision(
            other,
            {
                "review_id": item.review_id,
                "analysis_id": "review-notice",
                "decision_type": DecisionType.LEAVE_UNRESOLVED,
                "justification": "Copied from another analysis.",
                "reviewer": "reviewer-1",
            },
            item,
        )


def test_duplicate_human_submissions_are_idempotent() -> None:
    state, _, _ = contradictory_termination_state()
    item = _store_items(state)[0]
    payload = {
        "review_id": item.review_id,
        "decision_type": DecisionType.LEAVE_UNRESOLVED,
        "justification": "Need the missing amendment.",
        "reviewer": "reviewer-1",
        "timestamp": datetime.now(timezone.utc),
    }
    first = apply_human_decision(state, payload, item)
    state["human_decisions"] = first["human_decisions"]
    state["findings"] = first["findings"]
    second = apply_human_decision(state, payload, item)
    assert len(second["human_decisions"]) == 1
    assert second["decision"].justification == first["decision"].justification
    with pytest.raises(HumanDecisionValidationError, match="conflicting"):
        apply_human_decision(
            state,
            {
                **payload,
                "justification": "A conflicting later submission.",
            },
            item,
        )


def test_mixed_human_decisions() -> None:
    state, _, _, missing = unrelated_issues_state()
    items = _store_items(state)
    by_finding = {
        finding_id: item
        for item in items
        for finding_id in item.related_finding_ids
    }
    notice_item = next(item for item in items if "f_notice_30" in item.related_finding_ids)
    missing_item = by_finding[missing.finding_id]
    applied = apply_human_decisions(
        state,
        [
            {
                "review_id": notice_item.review_id,
                "decision_type": DecisionType.ACCEPT_INTERPRETATION,
                "selected_interpretation": notice_item.alternative_interpretations[0],
                "justification": "Authorized 30-day reading.",
                "reviewer": "reviewer-1",
            },
            {
                "review_id": missing_item.review_id,
                "decision_type": DecisionType.LEAVE_UNRESOLVED,
                "justification": "Schedule B is still unavailable.",
                "reviewer": "reviewer-1",
            },
        ],
    )
    assert applied["human_decisions"][notice_item.review_id].decision_type == (
        DecisionType.ACCEPT_INTERPRETATION
    )
    assert applied["human_decisions"][missing_item.review_id].decision_type == (
        DecisionType.LEAVE_UNRESOLVED
    )
    assert (
        applied["findings"]["f_notice_30"].current.human_resolution
        == HumanResolutionStatus.ACCEPTED
    )
    assert (
        applied["findings"][missing.finding_id].current.human_resolution
        == HumanResolutionStatus.UNRESOLVED
    )


def test_accepted_ambiguity_preserves_classification() -> None:
    state, finding_a, _ = contradictory_termination_state()
    item = _store_items(state)[0]
    original_status = finding_a.status
    original_quotes = [ev.exact_quote for ev in finding_a.evidence]
    result = apply_human_decision(
        state,
        {
            "review_id": item.review_id,
            "decision_type": DecisionType.ACCEPT_INTERPRETATION,
            "selected_interpretation": item.alternative_interpretations[0],
            "justification": "Counsel confirmed the listed reading.",
            "reviewer": "reviewer-1",
        },
        item,
    )
    updated = result["findings"][finding_a.finding_id].current
    assert updated.status == original_status == FindingStatus.AMBIGUOUS
    assert [ev.exact_quote for ev in updated.evidence] == original_quotes
    assert updated.human_resolution == HumanResolutionStatus.ACCEPTED
    assert updated.interpretation_status == InterpretationStatus.RESOLVED
    assert result["decision"].selected_interpretation == item.alternative_interpretations[0]


def test_leave_unresolved_preserves_status_and_closes_question() -> None:
    state, finding_a, _ = contradictory_termination_state()
    item = _store_items(state)[0]
    result = apply_human_decision(
        state,
        {
            "review_id": item.review_id,
            "option": 3,
            "reviewer": "reviewer-1",
            "justification": "Need the missing amendment.",
        },
        item,
    )
    updated = result["findings"][finding_a.finding_id].current
    assert updated.status == FindingStatus.AMBIGUOUS
    assert updated.human_resolution == HumanResolutionStatus.UNRESOLVED
    assert updated.interpretation_status == InterpretationStatus.UNRESOLVED
    state["human_decisions"] = result["human_decisions"]
    state["findings"] = result["findings"]
    assert pending_review_items(state) == []


def test_missing_information_item_has_no_fabricated_interpretations() -> None:
    state, _, _, missing = unrelated_issues_state()
    items = prepare_review_items(state)
    missing_item = next(
        item for item in items if missing.finding_id in item.related_finding_ids
    )
    package = package_from_review_item(missing_item)
    assert missing_item.alternative_interpretations == []
    assert package.additional_information
    assert package.question


def test_human_decisions_survive_later_reviewer_responses() -> None:
    state, finding_a, _ = contradictory_termination_state()
    item = _store_items(state)[0]
    result = apply_human_decision(
        state,
        {
            "review_id": item.review_id,
            "decision_type": DecisionType.PROVIDE_INTERPRETATION,
            "selected_interpretation": "A later amendment sets notice at 45 days.",
            "justification": "The parties signed Amendment 2.",
            "reviewer": "reviewer-1",
        },
        item,
    )
    later = finding_a.model_copy(update={"title": "Reviewer restated the notice issue."})
    merged = merge_findings(result["findings"], later)
    current = merged[finding_a.finding_id].current
    assert current.human_resolution == HumanResolutionStatus.PROVIDED
    assert current.interpretation_status == InterpretationStatus.RESOLVED
    assert [ev.exact_quote for ev in current.evidence] == [
        ev.exact_quote for ev in finding_a.evidence
    ]
    assert "Amendment 2" not in " ".join(ev.exact_quote for ev in current.evidence)
    assert result["human_decisions"][item.review_id].selected_interpretation.startswith(
        "A later amendment"
    )


def test_decision_list_position_is_rejected() -> None:
    state, _, _ = contradictory_termination_state()
    _store_items(state)
    with pytest.raises(HumanDecisionValidationError, match="list position"):
        apply_human_decision(state, ["not-a-decision"])  # type: ignore[arg-type]
