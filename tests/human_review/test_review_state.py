from __future__ import annotations

from datetime import datetime, timezone

import pytest

from contract_analysis.core.models import (
    DecisionType,
    FindingStatus,
    HumanResolutionStatus,
    Severity,
)
from contract_analysis.human_review import (
    HumanDecisionValidationError,
    apply_human_decision,
    format_review_item_terminal,
    package_from_review_item,
    pending_review_items,
    prepare_review_items,
    resolved_review_items,
    validate_human_decision,
)
from tests.human_review.review_fixtures import (
    contradictory_termination_state,
    review_finding,
    supported_risk_state,
    unrelated_issues_state,
)
from tests.validation.conftest import record_for


def test_contradictory_termination_clauses_cite_both_passages() -> None:
    state, _, _ = contradictory_termination_state()
    items = prepare_review_items(state)
    assert len(items) == 1
    item = items[0]
    quotes = " ".join(ev.exact_quote for ev in item.evidence)
    assert "thirty (30) days" in quotes
    assert "ninety (90) days" in quotes
    pages = {ev.page_number for ev in item.evidence}
    assert pages == {1, 3}
    package = package_from_review_item(item)
    assert package.question
    assert "?" in package.question
    assert package.page_numbers == [1, 3]
    assert len(package.interpretations) >= 2
    assert any(opt.consequences for opt in package.interpretations)
    text = format_review_item_terminal(item, state)
    assert "thirty (30) days" in text
    assert "ninety (90) days" in text
    assert "Question:" in text


def test_complete_human_review_evidence_fields() -> None:
    state, _, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    package = package_from_review_item(item)
    assert item.review_id
    assert item.related_finding_ids
    assert item.related_rule_ids
    assert item.related_sections
    assert package.page_numbers
    assert item.evidence
    assert item.explanation
    assert package.affected_parties
    assert item.alternative_interpretations
    assert package.additional_information
    assert package.question
    assert package.severity in {Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL}
    assert package.confidence
    assert package.resolution_status == HumanResolutionStatus.PENDING


def test_material_ambiguity_is_escalated() -> None:
    state, _, _ = contradictory_termination_state()
    assert prepare_review_items(state)


def test_supported_risk_does_not_interrupt() -> None:
    state, _ = supported_risk_state()
    assert prepare_review_items(state) == []


def test_minor_ambiguity_is_not_escalated() -> None:
    state, _ = supported_risk_state()
    document = state["document"]
    minor = review_finding(
        "f_minor",
        document=document,
        quote="commercially reasonable insurance",
        page_number=2,
        section_id="6.3",
        rule_id="RSK-01",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.LOW,
        title="Insurance wording is slightly open",
        observation="The adjective is broad.",
        reasoning="The wording is general but consequences are minor.",
        alternatives=["Read as a market standard."],
        consequences="",
    )
    state["findings"] = {"f_minor": record_for(minor)}
    assert prepare_review_items(state) == []


def test_related_findings_share_one_review_item() -> None:
    state, finding_a, finding_b = contradictory_termination_state()
    items = prepare_review_items(state)
    assert len(items) == 1
    assert set(items[0].related_finding_ids) == {finding_a.finding_id, finding_b.finding_id}


def test_unrelated_review_items_remain_separate() -> None:
    state, _, _, missing = unrelated_issues_state()
    items = prepare_review_items(state)
    assert len(items) >= 2
    finding_sets = [set(item.related_finding_ids) for item in items]
    assert any(missing.finding_id in group for group in finding_sets)
    notice_groups = [
        group for group in finding_sets if "f_notice_30" in group or "f_notice_90" in group
    ]
    assert notice_groups
    assert all(missing.finding_id not in group for group in notice_groups)


def test_accepted_interpretation_preserves_evidence() -> None:
    state, finding_a, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    state["human_review_items"] = {item.review_id: item}
    original_quotes = [ev.exact_quote for ev in finding_a.evidence]
    result = apply_human_decision(
        state,
        {
            "review_id": item.review_id,
            "decision_type": DecisionType.ACCEPT_INTERPRETATION,
            "selected_interpretation": item.alternative_interpretations[0],
            "justification": "Counsel confirmed the 30-day reading.",
            "reviewer": "reviewer-1",
            "timestamp": datetime.now(timezone.utc),
        },
        item,
    )
    updated = result["findings"][finding_a.finding_id].current
    assert updated.human_resolution == HumanResolutionStatus.ACCEPTED
    assert [ev.exact_quote for ev in updated.evidence] == original_quotes
    assert result["decision"].selected_interpretation == item.alternative_interpretations[0]


def test_user_provided_interpretation() -> None:
    state, _, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    decision = validate_human_decision(
        {
            "decision_type": DecisionType.PROVIDE_INTERPRETATION,
            "selected_interpretation": "A later amendment sets notice at 45 days.",
            "justification": "The parties signed Amendment 2.",
            "additional_information": "Amendment 2 dated 1 March.",
            "reviewer": "reviewer-1",
        },
        item,
    )
    assert decision.decision_type == DecisionType.PROVIDE_INTERPRETATION
    assert "Amendment 2" in decision.justification
    assert decision.selected_interpretation.startswith("A later amendment")


def test_leave_unresolved_does_not_repeat_request() -> None:
    state, _, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    state["human_review_items"] = {item.review_id: item}
    result = apply_human_decision(
        state,
        {
            "option": 3,
            "reviewer": "reviewer-1",
            "justification": "Need the missing amendment.",
        },
        item,
    )
    state["human_decisions"] = result["human_decisions"]
    state["findings"] = result["findings"]
    assert prepare_review_items(state) == []
    assert pending_review_items(state) == []
    resolved = resolved_review_items(state)
    assert resolved and resolved[0].review_id == item.review_id
    assert (
        state["human_decisions"][item.review_id].decision_type
        == DecisionType.LEAVE_UNRESOLVED
    )


def test_duplicate_decision_is_idempotent() -> None:
    state, _, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    state["human_review_items"] = {item.review_id: item}
    payload = {
        "option": 3,
        "reviewer": "reviewer-1",
        "justification": "Still unknown.",
    }
    first = apply_human_decision(state, payload, item)
    state["human_decisions"] = first["human_decisions"]
    state["findings"] = first["findings"]
    second = apply_human_decision(state, payload, item)
    assert second["decision"].review_id == first["decision"].review_id
    assert len(second["human_decisions"]) == 1
    with pytest.raises(HumanDecisionValidationError):
        apply_human_decision(
            state,
            {
                "option": 3,
                "reviewer": "reviewer-1",
                "justification": "A different unresolved reason.",
            },
            item,
        )


def test_decision_cannot_target_wrong_finding() -> None:
    state, _, _ = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    with pytest.raises(HumanDecisionValidationError):
        validate_human_decision(
            {
                "review_id": item.review_id,
                "finding_id": "f_unrelated",
                "decision_type": DecisionType.LEAVE_UNRESOLVED,
                "justification": "Wrong finding.",
                "reviewer": "reviewer-1",
            },
            item,
        )


def test_original_evidence_preserved_after_decision() -> None:
    state, finding_a, finding_b = contradictory_termination_state()
    item = prepare_review_items(state)[0]
    original = {
        finding_a.finding_id: [ev.exact_quote for ev in finding_a.evidence],
        finding_b.finding_id: [ev.exact_quote for ev in finding_b.evidence],
    }
    state["human_review_items"] = {item.review_id: item}
    result = apply_human_decision(
        state,
        {
            "decision_type": DecisionType.ACCEPT_INTERPRETATION,
            "selected_interpretation": item.alternative_interpretations[0],
            "justification": "Authorized reading.",
            "reviewer": "reviewer-1",
        },
        item,
    )
    for finding_id, quotes in original.items():
        current = result["findings"][finding_id].current
        assert [ev.exact_quote for ev in current.evidence] == quotes


def test_generic_followup_does_not_merge_unrelated_ambiguities() -> None:
    state, _ = supported_risk_state()
    document = state["document"]
    shared = ["Request human judgment if the ambiguity is material."]
    first = review_finding(
        "f_insurance", document=document, quote="commercially reasonable insurance",
        page_number=2, section_id="6.3", rule_id="RSK-01",
        title="Insurance interpretation", missing=shared,
    )
    second = review_finding(
        "f_notice", document=document, quote="thirty (30) days",
        page_number=1, section_id="4.1", rule_id="LIF-01",
        title="Termination interpretation", missing=shared,
    )
    state["findings"] = {f.finding_id: record_for(f) for f in (first, second)}
    groups = [set(item.related_finding_ids) for item in prepare_review_items(state)]
    assert len(groups) == 2
    assert {"f_insurance"} in groups
    assert {"f_notice"} in groups
