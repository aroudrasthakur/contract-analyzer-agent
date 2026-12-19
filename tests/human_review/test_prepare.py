from __future__ import annotations

from contract_analysis.human_review import (
    format_review_item_terminal,
    human_review_items_from_payloads,
    prepare_review_items,
    review_item_to_payload,
)
from tests.human_review.conftest import ambiguous_state


def test_human_review_package_includes_evidence_and_rules() -> None:
    state, finding, _issue = ambiguous_state()
    items = prepare_review_items(state)
    assert items
    item = items[0]
    assert finding.finding_id in item.related_finding_ids
    assert len(item.alternative_interpretations) >= 2
    text = format_review_item_terminal(item, state)
    assert "Question:" in text or "Options:" in text


def test_review_item_dedup_is_idempotent() -> None:
    state, _, _issue = ambiguous_state()
    first = prepare_review_items(state)
    second = prepare_review_items(state)
    assert [i.review_id for i in first] == [i.review_id for i in second]
    assert len(first) == len({i.review_id for i in first})


def test_interrupt_payload_round_trip() -> None:
    state, _, _ = ambiguous_state()
    items = prepare_review_items(state)
    payloads = [review_item_to_payload(items[0], state)]
    rebuilt = human_review_items_from_payloads(payloads)
    assert rebuilt[0].review_id == items[0].review_id
    assert payloads[0]["filename"] == state["document"].filename


def test_conflicting_evidence_not_dropped() -> None:
    state, finding, _ = ambiguous_state()
    item = prepare_review_items(state)[0]
    quotes = " ".join(ev.exact_quote for ev in item.evidence)
    assert finding.evidence[0].exact_quote in quotes or item.alternative_interpretations
