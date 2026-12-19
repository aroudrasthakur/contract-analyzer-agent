"""Structured review JSON parsing for the three response schemas."""

from __future__ import annotations

import json

from contract_analysis.agents.review_parse import parse_review_draft, parse_structured_response
from contract_analysis.agents.review_schemas import ReviewResponse, TargetedReviewResponse
from tests.integration.review_helpers import complete_review_payload, targeted_repair_payload


def test_complete_review_response_parses() -> None:
    draft, error = parse_review_draft(json.dumps(complete_review_payload()))
    assert error is None
    assert isinstance(draft, ReviewResponse)
    assert draft.contract_type == "SERVICE_AGREEMENT"
    assert draft.open_ended_review_status.value == "ASSESSED"
    assert draft.rulebook_assessments
    assert draft.evidence[0].local_evidence_ref == "E1"


def test_legacy_review_draft_is_rejected() -> None:
    payload = {
        "classification": {"primary_type": "SERVICE_AGREEMENT"},
        "rule_applicability": [{"rule_id": "GEN-01", "applicable": True}],
        "findings": [],
        "review_status": "complete",
        "needs_human_judgment": False,
    }
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error


def test_targeted_repair_does_not_require_full_coverage() -> None:
    parsed, error = parse_structured_response(
        json.dumps(targeted_repair_payload()),
        schema_name="TargetedReviewResponse",
    )
    assert error is None
    assert isinstance(parsed, TargetedReviewResponse)


def test_clear_criterion_does_not_require_severity() -> None:
    payload = complete_review_payload()
    criterion = payload["rulebook_assessments"][0]["criterion_assessments"][0]
    assert "severity" not in criterion
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None


def test_execution_fields_are_forbidden() -> None:
    payload = complete_review_payload()
    payload["review_complete"] = True
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error
