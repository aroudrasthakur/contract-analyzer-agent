"""Structured review JSON parsing and enum normalization."""

from __future__ import annotations

import json

from contract_analysis.agents.review_parse import parse_review_draft
from contract_analysis.core.models import Confidence, FindingStatus, Severity, Verdict


def test_parse_review_draft_normalizes_lowercase_enums_and_null_confidence() -> None:
    payload = {
        "classification": {
            "primary_type": "service_agreement",
            "confidence": None,
            "explanation": "Titled services agreement.",
        },
        "rule_applicability": [
            {
                "rule_id": "GEN-01",
                "applicable": True,
                "applicability_reason": "Parties are named.",
            }
        ],
        "rule_outcomes": [
            {
                "rule_id": "GEN-01",
                "classification": "clear",
                "finding_ids": ["finding_parties"],
            }
        ],
        "findings": [
            {
                "finding_id": "finding_parties",
                "rule_id": "GEN-01",
                "title": "Contracting parties identified",
                "observation": "Provider and Customer are named.",
                "status": "clear",
                "severity": "low",
                "confidence": None,
                "summary": "The preamble names both parties.",
                "evidence": [
                    {
                        "page_number": 1,
                        "exact_quote": "Northbridge Analytics LLC",
                    }
                ],
            }
        ],
        "verification_results": [
            {
                "finding_id": "finding_parties",
                "verdict": "supported",
                "explanation": "The quote names the provider.",
            }
        ],
        "review_status": "Complete",
    }
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    assert draft.classification is not None
    assert draft.classification.primary_type == "SERVICE_AGREEMENT"
    assert draft.classification.confidence == "LOW"
    assert draft.findings[0].status == FindingStatus.CLEAR
    assert draft.findings[0].severity == Severity.LOW
    assert draft.findings[0].confidence == Confidence.LOW
    assert draft.findings[0].reasoning == "The preamble names both parties."
    assert draft.rule_outcomes[0].classification == FindingStatus.CLEAR
    assert draft.verification_results[0].verdict == Verdict.SUPPORTED
    assert draft.review_status == "complete"


def test_parse_review_draft_accepts_live_model_aliases() -> None:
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
    assert error is None
    assert draft is not None
    assert draft.classification is not None
    assert draft.classification.primary_type == "SERVICE_AGREEMENT"
    assert draft.findings[0].status == FindingStatus.CLEAR
    assert draft.findings[0].title == "GEN-01"
    assert draft.findings[0].observation == "The preamble names both parties."
    assert draft.rule_outcomes[0].classification == FindingStatus.CLEAR
    assert draft.verification_results[0].verdict == Verdict.SUPPORTED
    assert draft.human_review_questions == ["Confirm the contracting parties."]


def test_parse_review_draft_accepts_dict_rule_maps_and_finding_text() -> None:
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
    assert error is None
    assert draft is not None
    assert draft.rule_applicability[0].rule_id == "GEN-01"
    assert draft.rule_applicability[0].applicable is True
    assert draft.rule_outcomes[0].classification == FindingStatus.CLEAR
    assert draft.findings[0].status == FindingStatus.CLEAR
    assert draft.findings[0].evidence[0].exact_quote == "Northbridge Analytics LLC"
    assert draft.verification_results[0].explanation == "Quote is present."


def test_parse_review_draft_accepts_string_evidence_quotes() -> None:
    payload = {
        "findings": [
            {
                "finding_id": "finding_fee",
                "rule_id": "FIN-01",
                "status": "CLEAR",
                "severity": "NONE",
                "title": "Fee stated",
                "observation": "A monthly fee is stated.",
                "evidence": ["Customer shall pay a monthly fee of $1,000.00."],
            }
        ],
        "review_status": "complete",
    }
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    assert draft.findings[0].evidence[0].exact_quote == (
        "Customer shall pay a monthly fee of $1,000.00."
    )
