from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from contract_analysis.core.models import (
    DecisionType,
    Document,
    Evidence,
    ExtractionStatus,
    Finding,
    FindingStatus,
    HumanDecision,
    Page,
    Severity,
)
from tests.core.conftest import DOC_ID, make_evidence, make_finding


def test_document_valid(sample_document: Document) -> None:
    assert sample_document.page_count == 1
    assert sample_document.pages[0].extraction_status == ExtractionStatus.COMPLETE


def test_document_id_must_be_sha256() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id="not-a-hash",
            filename="x.pdf",
            page_count=1,
            pages=[
                Page(page_number=1, text="x", extraction_status=ExtractionStatus.COMPLETE)
            ],
        )


def test_document_pages_must_be_contiguous() -> None:
    with pytest.raises(ValidationError):
        Document(
            document_id=DOC_ID,
            filename="x.pdf",
            page_count=2,
            pages=[
                Page(page_number=1, text="a", extraction_status=ExtractionStatus.COMPLETE),
                Page(page_number=3, text="b", extraction_status=ExtractionStatus.COMPLETE),
            ],
        )


def test_evidence_quote_length_matches_offsets() -> None:
    with pytest.raises(ValidationError):
        make_evidence(exact_quote="short", start_offset=0, end_offset=10)


def test_risk_finding_requires_evidence() -> None:
    with pytest.raises(ValidationError):
        Finding(
            finding_id="f_risk",
            task_id="t1",
            agent_role="FINANCIAL",
            rule_id="rule_payment_terms",
            title="Payment timing",
            observation="Potential issue",
            status=FindingStatus.RISK_IDENTIFIED,
            severity=Severity.MEDIUM,
            reasoning="No supporting quote provided.",
            evidence=[],
        )


def test_risk_finding_valid_with_evidence() -> None:
    finding = make_finding(
        "f_risk",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.HIGH,
        with_evidence=True,
    )
    assert finding.evidence[0].exact_quote == "Payment shall"


def test_clear_finding_rejects_high_severity() -> None:
    with pytest.raises(ValidationError):
        Finding(
            finding_id="f1",
            task_id="t1",
            agent_role="FINANCIAL",
            rule_id="r1",
            title="t",
            observation="o",
            status=FindingStatus.CLEAR,
            severity=Severity.HIGH,
            reasoning="r",
        )


def test_clear_finding_requires_severity_none() -> None:
    with pytest.raises(ValidationError, match="CLEAR requires severity NONE"):
        Finding(
            finding_id="f1",
            task_id="t1",
            agent_role="FINANCIAL",
            rule_id="r1",
            title="t",
            observation="o",
            status=FindingStatus.CLEAR,
            severity=Severity.LOW,
            reasoning="r",
        )


def test_missing_finding_rejects_medium_severity() -> None:
    with pytest.raises(ValidationError, match="MISSING allows severity NONE or LOW only"):
        Finding(
            finding_id="f1",
            task_id="t1",
            agent_role="FINANCIAL",
            rule_id="r1",
            title="t",
            observation="o",
            status=FindingStatus.MISSING,
            severity=Severity.MEDIUM,
            reasoning="r",
        )


def test_human_decision_requires_timezone() -> None:
    with pytest.raises(ValidationError):
        HumanDecision(
            review_id="rev1",
            decision_type=DecisionType.LEAVE_UNRESOLVED,
            justification="Undecided",
            reviewer="analyst",
            timestamp=datetime(2026, 1, 1, 12, 0, 0),
        )


def test_human_decision_provide_requires_interpretation() -> None:
    with pytest.raises(ValidationError):
        HumanDecision(
            review_id="rev1",
            decision_type=DecisionType.PROVIDE_INTERPRETATION,
            selected_interpretation=None,
            justification="Need text",
            reviewer="analyst",
            timestamp=datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc),
        )


def test_evidence_single_document_only() -> None:
    other_doc = "cd" * 32
    with pytest.raises(ValidationError):
        Finding(
            finding_id="f_multi",
            task_id="t1",
            agent_role="FINANCIAL",
            rule_id="rule_payment_terms",
            title="Payment timing",
            observation="Mixed doc evidence",
            status=FindingStatus.RISK_IDENTIFIED,
            severity=Severity.MEDIUM,
            reasoning="Invalid evidence set.",
            evidence=[
                make_evidence(document_id=DOC_ID),
                make_evidence(document_id=other_doc),
            ],
        )