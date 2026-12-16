"""Shared fixtures for core unit tests."""

from __future__ import annotations

import pytest

from contract_analysis.core.models import (
    Document,
    Evidence,
    ExtractionStatus,
    Finding,
    FindingStatus,
    Page,
    Severity,
    SourceSpan,
    SpecialistRole,
)

DOC_ID = "ab" * 32
CLAUSE_TEXT = "Payment shall be due within thirty (30) days of invoice receipt."


@pytest.fixture
def sample_page_text() -> str:
    return CLAUSE_TEXT


@pytest.fixture
def sample_document(sample_page_text: str) -> Document:
    return Document(
        document_id=DOC_ID,
        filename="inline-fixture.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text=sample_page_text,
                extraction_status=ExtractionStatus.COMPLETE,
            )
        ],
        extraction_warnings=[],
    )


def make_evidence(
    *,
    document_id: str = DOC_ID,
    chunk_id: str = "chunk_001",
    section_id: str = "sec_payment",
    page_number: int = 1,
    exact_quote: str = "Payment shall",
    start_offset: int = 0,
    end_offset: int | None = None,
) -> Evidence:
    if end_offset is None:
        end_offset = start_offset + len(exact_quote)
    return Evidence(
        document_id=document_id,
        chunk_id=chunk_id,
        section_id=section_id,
        page_number=page_number,
        exact_quote=exact_quote,
        start_offset=start_offset,
        end_offset=end_offset,
    )


def make_finding(
    finding_id: str,
    *,
    status: FindingStatus = FindingStatus.CLEAR,
    severity: Severity = Severity.NONE,
    with_evidence: bool = False,
) -> Finding:
    evidence = [make_evidence()] if with_evidence or status == FindingStatus.RISK_IDENTIFIED else []
    if status == FindingStatus.RISK_IDENTIFIED:
        severity = Severity.MEDIUM if severity == Severity.NONE else severity
    return Finding(
        finding_id=finding_id,
        task_id=f"task_{finding_id}",
        agent_role=SpecialistRole.FINANCIAL,
        rule_id="rule_payment_terms",
        title="Payment timing",
        observation="Clause states payment due after invoice.",
        status=status,
        severity=severity,
        reasoning="Direct reading of payment language.",
        evidence=evidence,
    )


@pytest.fixture
def sample_source_span() -> SourceSpan:
    return SourceSpan(page_number=1, start_offset=0, end_offset=len(CLAUSE_TEXT))