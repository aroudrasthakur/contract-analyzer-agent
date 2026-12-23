"""Strict structured-review parsing. Permissive normalization was intentionally removed."""

from __future__ import annotations

import json

from contract_analysis.agents.review_parse import materialize_review, parse_review_draft
from contract_analysis.agents.review_schema import (
    openai_review_response_format,
    structured_review_json_schema,
)
from contract_analysis.core.models import (
    Document,
    ExtractionStatus,
    FindingStatus,
    Page,
    Severity,
    Verdict,
)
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


def test_schema_keeps_all_general_rule_ids_and_allows_unscoped_findings() -> None:
    schema = structured_review_json_schema()
    finding = schema["$defs"]["FindingReview"]["properties"]
    assignment = schema["$defs"]["RuleAssignmentReview"]["properties"]["rule_id"]
    outcome = schema["$defs"]["RuleOutcomeReview"]["properties"]["rule_id"]
    criterion = schema["$defs"]["CriterionAssessmentDraft"]["properties"]["rule_id"]
    finding_rule_ids = set(finding["rule_id"]["enum"])
    related_rule_ids = set(finding["rule_ids"]["items"]["enum"])
    assert registry.ALL_GENERAL_RULE_IDS <= finding_rule_ids
    assert "" in finding_rule_ids
    assert related_rule_ids == set(registry.ALL_GENERAL_RULE_IDS)
    assert set(assignment["enum"]) == set(registry.ALL_GENERAL_RULE_IDS)
    assert set(outcome["enum"]) == set(registry.ALL_GENERAL_RULE_IDS)
    assert set(criterion["enum"]) == set(registry.ALL_GENERAL_RULE_IDS)
    assert "" not in assignment["enum"]
    assert len(registry.ALL_GENERAL_RULE_IDS) == 31
    required = set(schema["$defs"]["FindingReview"]["required"])
    assert required == set(finding)


def test_unscoped_finding_parses_and_materializes_without_a_rule_id() -> None:
    payload = complete_review_payload()
    payload["findings"].append(
        {
            "finding_id": "finding_open",
            "issue_id": None,
            "rule_id": "",
            "rule_ids": [],
            "title": "Unscoped observation",
            "observation": "A commercial term is present outside the loaded rulebook.",
            "status": "UNVERIFIED",
            "severity": "LOW",
            "confidence": "LOW",
            "reasoning": "The reviewer recorded the observation without a rule assignment.",
            "evidence": [],
            "related_evidence": [],
            "conflicting_evidence": [],
            "missing_information": [],
            "alternative_interpretations": [],
            "recommended_action": "",
            "affected_parties": [],
            "company_policy_ids": [],
            "criterion_assessments": [],
            "calculation_records": [],
            "consequences": "",
            "verification_status": None,
            "human_review_question": None,
        }
    )
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    document = Document(
        document_id="ab" * 32,
        filename="inline.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text="Services Agreement",
                extraction_status=ExtractionStatus.COMPLETE,
            )
        ],
    )
    materialized = materialize_review(draft, document)
    open_finding = next(item for item in materialized["findings"] if item.finding_id == "finding_open")
    assert open_finding.rule_id == ""
    assert open_finding.rule_ids == []


def test_unknown_finding_rule_id_is_still_rejected() -> None:
    payload = complete_review_payload()
    payload["findings"][0]["rule_id"] = "OPEN-01"
    payload["findings"][0]["rule_ids"] = ["OPEN-01"]
    draft, error = parse_review_draft(json.dumps(payload))
    assert draft is None
    assert error is not None
    assert "unknown rule_id" in error


def test_materialize_mirrors_canonical_verification_onto_the_finding() -> None:
    payload = complete_review_payload()
    payload["findings"][0]["status"] = "AMBIGUOUS"
    payload["findings"][0]["severity"] = "MEDIUM"
    payload["findings"][0]["verification_status"] = "AMBIGUOUS"
    payload["verification_results"][0]["verdict"] = "SUPPORTED"
    payload["verification_results"][0]["explanation"] = (
        "The quoted language supports that competing readings remain open."
    )
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    document = Document(
        document_id="ab" * 32,
        filename="inline.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text='Northbridge Analytics LLC ("Provider") and Helio Retail Inc. ("Customer")',
                extraction_status=ExtractionStatus.COMPLETE,
            )
        ],
    )
    materialized = materialize_review(draft, document)
    finding = materialized["findings"][0]
    result = materialized["verification_results"][0]
    assert finding.status == FindingStatus.AMBIGUOUS
    assert result.verdict == Verdict.SUPPORTED
    assert finding.verification_status == Verdict.SUPPORTED

