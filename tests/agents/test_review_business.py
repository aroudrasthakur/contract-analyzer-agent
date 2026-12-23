"""Business validation after strict schema acceptance."""

from __future__ import annotations

import json

from contract_analysis.agents.review_business import validate_review_business
from contract_analysis.agents.review_parse import parse_review_draft
from contract_analysis.core.models import Document, ExtractionStatus, Page
from contract_analysis.core.state import initial_review_state
from tests.integration.review_helpers import complete_review_payload, ensure_strict_review_payload


def _state():
    document = Document(
        document_id="ab" * 32,
        filename="inline.pdf",
        page_count=1,
        pages=[Page(page_number=1, text="Services Agreement", extraction_status=ExtractionStatus.COMPLETE)],
    )
    return initial_review_state(document, analysis_id="business-test")


def test_mandatory_rule_cannot_be_marked_not_applicable() -> None:
    payload = complete_review_payload()
    for row in payload["rule_applicability"]:
        if row["rule_id"] == "GEN-01":
            row["applicable"] = False
            row["applicability_reason"] = "The preamble names the parties, but this rule is excluded."
    for row in payload["rule_outcomes"]:
        if row["rule_id"] == "GEN-01":
            row["classification"] = "NOT_APPLICABLE"
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    errors = validate_review_business(draft, _state())
    assert any("GEN-01" in item and "mandatory" in item for item in errors)


def test_initial_review_requires_every_loaded_rule() -> None:
    payload = complete_review_payload()
    payload["rule_applicability"] = [
        row for row in payload["rule_applicability"] if row["rule_id"] != "CMP-05"
    ]
    payload["rule_outcomes"] = [
        row for row in payload["rule_outcomes"] if row["rule_id"] != "CMP-05"
    ]
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    errors = validate_review_business(draft, _state())
    assert any("CMP-05" in item for item in errors)


def test_missing_language_exclusion_names_rule_and_repair() -> None:
    payload = complete_review_payload()
    for row in payload["rule_applicability"]:
        if row["rule_id"] == "RSK-09":
            row["applicable"] = False
            row["applicability_reason"] = (
                "The agreement does not contain an insurance requirement."
            )
    for row in payload["rule_outcomes"]:
        if row["rule_id"] == "RSK-09":
            row["classification"] = "NOT_APPLICABLE"
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    errors = validate_review_business(draft, _state())
    match = next(item for item in errors if "RSK-09" in item)
    assert "missing language is not sufficient justification for exclusion" in match
    assert "Rejected reason:" in match
    assert "positive scope reason for RSK-09" in match
    assert "mark RSK-09 applicable and review it" in match


def test_correction_turn_allows_partial_rule_arrays() -> None:
    payload = complete_review_payload(
        rule_applicability=[],
        rule_outcomes=[],
        review_status="corrected",
    )
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    state = _state()
    state["validation_feedback"] = "Correct the citation."
    from contract_analysis.core.models import FindingStatus, RuleAssignment, RuleOutcome
    from tests.integration.review_helpers import coverage_rows

    applicability, outcomes = coverage_rows()
    state["rule_applicability"] = {
        row["rule_id"]: RuleAssignment(
            rule_id=row["rule_id"],
            applicable=row["applicable"],
            applicability_reason=row["applicability_reason"],
            supporting_evidence=[],
        )
        for row in applicability
    }
    state["rule_outcomes"] = {
        row["rule_id"]: RuleOutcome(
            rule_id=row["rule_id"],
            classification=FindingStatus(row["classification"]),
            finding_ids=row["finding_ids"],
            notes=row["notes"],
        )
        for row in outcomes
    }
    errors = validate_review_business(draft, state)
    assert not any("exactly once" in item for item in errors)


def test_unscoped_finding_is_accepted() -> None:
    payload = complete_review_payload()
    payload["findings"].append(
        {
            "finding_id": "finding_open",
            "rule_id": "",
            "rule_ids": [],
            "title": "Unscoped observation",
            "observation": "A commercial term is present outside the loaded rulebook.",
            "status": "UNVERIFIED",
            "severity": "LOW",
            "confidence": "LOW",
            "reasoning": "The reviewer recorded the observation without a rule assignment.",
            "evidence": [],
        }
    )
    draft, error = parse_review_draft(json.dumps(ensure_strict_review_payload(payload)))
    assert error is None
    assert draft is not None
    errors = validate_review_business(draft, _state())
    assert errors == []


def test_duplicate_verification_for_one_finding_is_rejected() -> None:
    payload = complete_review_payload()
    payload["verification_results"].append(dict(payload["verification_results"][0]))
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None
    errors = validate_review_business(draft, _state())
    assert any("duplicate verification" in item for item in errors)
