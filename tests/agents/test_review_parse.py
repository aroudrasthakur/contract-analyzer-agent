"""Strict structured-review parsing. Permissive normalization was intentionally removed."""

from __future__ import annotations

import json

from contract_analysis.agents.review_parse import parse_review_draft
from contract_analysis.agents.review_schema import (
    openai_review_response_format,
    structured_review_json_schema,
)
from contract_analysis.core.models import FindingStatus, Severity, Verdict
from contract_analysis.rules import registry
from tests.integration.review_helpers import complete_review_payload


def test_parse_review_draft_accepts_complete_strict_payload() -> None:
    payload = complete_review_payload()
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    assert draft.findings[0].status == FindingStatus.CLEAR
    assert draft.findings[0].severity == Severity.NONE
    assert draft.verification_results[0].verdict == Verdict.SUPPORTED
    assert draft.review_status.value == "complete"


def test_parse_review_draft_rejects_lowercase_enums_and_null_confidence() -> None:
    # The previous parser folded enum case and replaced null confidence with LOW.
    payload = complete_review_payload()
    payload["classification"]["primary_type"] = "service_agreement"
    payload["classification"]["confidence"] = None
    payload["findings"][0]["status"] = "clear"
    payload["review_status"] = "Complete"
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error is not None
    assert "schema validation" in error


def test_parse_review_draft_rejects_live_model_aliases() -> None:
    # Aliases such as PASS, finding_status, and object-form questions are rejected.
    payload = {
        "classification": {"type": "SERVICE_AGREEMENT"},
        "rule_applicability": [{"rule_id": "GEN-01", "applicable": True}],
        "rule_outcomes": [{"rule_id": "GEN-01", "outcome": "PASS"}],
        "findings": [
            {
                "finding_id": "finding_parties",
                "rule_id": "GEN-01",
                "finding_status": "PASS",
                "severity": "NONE",
                "confidence": "HIGH",
                "explanation": "The preamble names both parties.",
                "evidence": [
                    {"page_number": 1, "exact_quote": "Northbridge Analytics LLC"}
                ],
            }
        ],
        "verification_results": [
            {"finding_id": "finding_parties", "verification_verdict": "NOT_APPLICABLE"}
        ],
        "human_review_questions": [
            {"question_id": "q1", "question": "Confirm the contracting parties."}
        ],
        "review_status": "draft",
    }
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error is not None


def test_parse_review_draft_rejects_dict_rule_maps_and_finding_text() -> None:
    payload = {
        "classification": {},
        "rule_applicability": {"GEN-01": {"applicable": True}},
        "rule_outcomes": {"GEN-01": "PASS"},
        "findings": [
            {
                "finding_id": "finding_parties",
                "rule_id": "GEN-01",
                "classification": "CLEAR",
                "severity": "NONE",
                "confidence": "HIGH",
                "page": 1,
                "section": "Preamble",
                "text": "Northbridge Analytics LLC",
            }
        ],
        "verification_results": [
            {
                "finding_id": "finding_parties",
                "verification_verdict": "SUPPORTED",
                "verification_details": "Quote is present.",
            }
        ],
        "review_status": "complete",
    }
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error is not None


def test_parse_review_draft_rejects_string_evidence_quotes() -> None:
    payload = complete_review_payload()
    payload["findings"][0]["evidence"] = ["Customer shall pay a monthly fee of $1,000.00."]
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error is not None


def test_parse_review_draft_rejects_fenced_or_prose_wrapped_json() -> None:
    payload = complete_review_payload()
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    draft, error = parse_review_draft(fenced)
    assert draft is None
    assert error == "structured review output was not valid JSON"
    prose = "Here is the review:\n" + json.dumps(payload)
    draft, error = parse_review_draft(prose)
    assert draft is None
    assert error == "structured review output was not valid JSON"


def test_parse_review_draft_rejects_string_booleans_and_extra_properties() -> None:
    payload = complete_review_payload()
    payload["needs_human_judgment"] = "false"
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error is not None
    assert "boolean" in error.lower() or "needs_human_judgment" in error

    payload = complete_review_payload()
    payload["unexpected_field"] = True
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error is not None


def test_openai_schema_uses_dynamic_rule_ids(monkeypatch) -> None:
    monkeypatch.setattr(registry, "ALL_GENERAL_RULE_IDS", frozenset({"GEN-01", "NEW-99"}))
    schema = structured_review_json_schema()
    encoded = json.dumps(schema)
    assert "NEW-99" in encoded
    assert "GEN-01" in encoded
    response_format = openai_review_response_format()
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["name"] == "contract_review"
    assert response_format["json_schema"]["schema"]["additionalProperties"] is False
