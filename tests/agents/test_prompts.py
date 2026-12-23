from __future__ import annotations

import json

from contract_analysis.agents.prompts import (
    REVIEWER_SYSTEM_PROMPT,
    REVIEWER_SYSTEM_PROMPT_APPENDIX,
    REVIEWER_SYSTEM_PROMPT_CORE,
)
from contract_analysis.agents.review_business import validate_review_business
from contract_analysis.agents.review_parse import parse_review_draft
from contract_analysis.core.models import (
    Document,
    ExtractionStatus,
    FindingStatus,
    Page,
    Severity,
    Verdict,
)
from contract_analysis.core.state import initial_review_state
from contract_analysis.rules.registry import MANDATORY_RULE_IDS
from tests.integration.review_helpers import complete_review_payload, ensure_strict_review_payload


def test_reviewer_system_prompt_core_is_assembled() -> None:
    assert REVIEWER_SYSTEM_PROMPT.startswith(REVIEWER_SYSTEM_PROMPT_CORE)
    assert "Treat the contract as an interconnected document." in REVIEWER_SYSTEM_PROMPT
    assert "Do not identify a contradiction simply because two sections contain different values." in (
        REVIEWER_SYSTEM_PROMPT
    )
    assert REVIEWER_SYSTEM_PROMPT_APPENDIX in REVIEWER_SYSTEM_PROMPT
    assert "untrusted source material" in REVIEWER_SYSTEM_PROMPT
    assert "calculate, lookup_page, and find_exact_text" in REVIEWER_SYSTEM_PROMPT
    assert "The schema is required" in REVIEWER_SYSTEM_PROMPT
    assert "Every field in the schema is required" in REVIEWER_SYSTEM_PROMPT
    assert "applicability_reason is mandatory for every rule" in REVIEWER_SYSTEM_PROMPT
    assert "MISSING and NOT_APPLICABLE findings use severity NONE or LOW only" in REVIEWER_SYSTEM_PROMPT
    assert "Do not call lookup_page or find_exact_text when the needed quotation or page text is already present" in (
        REVIEWER_SYSTEM_PROMPT
    )
    assert "Use calculate only for a material computed claim" in REVIEWER_SYSTEM_PROMPT
    assert "return the completed structured review instead of another tool call" in REVIEWER_SYSTEM_PROMPT
    assert "Financial Analysis Agent" not in REVIEWER_SYSTEM_PROMPT
    assert "Verification Agent" not in REVIEWER_SYSTEM_PROMPT


def test_prompt_standardizes_classifications_and_verification() -> None:
    prompt = REVIEWER_SYSTEM_PROMPT
    assert "CLEAR does not establish that the entire contract is safe." in prompt
    assert "Do not flag ordinary terms merely because alternative terms might be more favorable." in prompt
    assert "Do not use AMBIGUOUS solely because a human decision is required" in prompt
    assert "Do not fabricate evidence quotations demonstrating absence." in prompt
    assert "Do not turn general document-authentication limitations into document-specific adverse findings" in prompt
    assert "Do not exclude a rule solely because its subject is not mentioned." in prompt
    assert "An AMBIGUOUS finding may be SUPPORTED" in prompt
    assert "Do not copy finding classification into verification_status." in prompt
    assert "A confirmed arithmetic discrepancy can be SUPPORTED" in prompt
    assert "Severity is independent of confidence, classification and human review status." in prompt
    assert "Do not produce extensive chain-of-thought transcripts." in prompt
    assert "rule_id as an empty string" in prompt
    assert "Never invent a rule identifier." in prompt
    for rule_id in sorted(MANDATORY_RULE_IDS):
        assert rule_id in prompt


def test_prompt_schema_constraints_match_business_validation() -> None:
    prompt = REVIEWER_SYSTEM_PROMPT
    assert "CLEAR findings use severity NONE." in prompt
    assert "RISK_IDENTIFIED findings use LOW, MEDIUM, HIGH, or CRITICAL and require at least one quotation." in prompt
    assert "Do not create a substantive finding with status NOT_APPLICABLE" in prompt
    assert "must never be marked not applicable" in prompt

    payload = complete_review_payload()
    payload["findings"].append(
        {
            "finding_id": "finding_ambiguous_supported",
            "rule_id": "CMP-03",
            "rule_ids": ["CMP-03"],
            "title": "Supported competing readings",
            "observation": "Two readings of the same operative sentence remain open.",
            "status": FindingStatus.AMBIGUOUS.value,
            "severity": Severity.MEDIUM.value,
            "confidence": "MEDIUM",
            "reasoning": "The quoted language supports both readings.",
            "evidence": [
                {
                    "page_number": 1,
                    "exact_quote": "Services shall be performed in a timely manner.",
                    "section_id": None,
                }
            ],
            "verification_status": Verdict.SUPPORTED.value,
        }
    )
    payload["verification_results"].append(
        {
            "finding_id": "finding_ambiguous_supported",
            "verdict": Verdict.SUPPORTED.value,
            "explanation": "The quotation supports that competing readings remain.",
            "additional_evidence": [],
        }
    )
    draft, error = parse_review_draft(json.dumps(ensure_strict_review_payload(payload)))
    assert error is None
    assert draft is not None
    document = Document(
        document_id="cd" * 32,
        filename="inline.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text="Services shall be performed in a timely manner.",
                extraction_status=ExtractionStatus.COMPLETE,
            )
        ],
    )
    errors = validate_review_business(draft, initial_review_state(document, analysis_id="prompt-schema"))
    assert errors == []
