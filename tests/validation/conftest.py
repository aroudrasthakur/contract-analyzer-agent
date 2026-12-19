"""Fixtures for validation tests."""

from __future__ import annotations

from contract_analysis.core.models import (
    ContractClassification,
    ContractType,
    Confidence,
    Document,
    Evidence,
    ExtractionStatus,
    Finding,
    FindingRecord,
    Page,
    ReviewRule,
    SpecialistRole,
)
from contract_analysis.core.state import initial_review_state
from tests.core.conftest import DOC_ID, CLAUSE_TEXT, make_finding

CLAUSE_TEXT_B = (
    "Either party may terminate with thirty (30) days notice. "
    "Termination for convenience is permitted."
)


def make_document(*, page_text: str = CLAUSE_TEXT, unreadable: bool = False) -> Document:
    return Document(
        document_id=DOC_ID,
        filename="fictional-msa.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text=page_text,
                extraction_status=(
                    ExtractionStatus.UNREADABLE
                    if unreadable
                    else ExtractionStatus.COMPLETE
                ),
            )
        ],
    )


def make_pages_document(
    pages: list[tuple[str, ExtractionStatus] | str],
    *,
    filename: str = "fictional-msa.pdf",
) -> Document:
    page_models: list[Page] = []
    for index, item in enumerate(pages, start=1):
        if isinstance(item, tuple):
            text, status = item
        else:
            text, status = item, ExtractionStatus.COMPLETE
        page_models.append(
            Page(page_number=index, text=text, extraction_status=status)
        )
    return Document(
        document_id=DOC_ID,
        filename=filename,
        page_count=len(page_models),
        pages=page_models,
    )


def page_evidence(
    document: Document,
    quote: str,
    *,
    page_number: int = 1,
    section_id: str = "",
    start_offset: int | None = None,
) -> Evidence:
    page_text = document.pages[page_number - 1].text
    start = page_text.find(quote) if start_offset is None else start_offset
    if start < 0:
        start = 0
    return Evidence(
        document_id=document.document_id,
        page_number=page_number,
        section_id=section_id,
        exact_quote=quote,
        start_offset=start,
        end_offset=start + len(quote),
    )


def sample_rule(rule_id: str = "FIN-01") -> ReviewRule:
    return ReviewRule(
        rule_id=rule_id,
        category="Financial",
        name="Payment terms",
        assigned_agent=SpecialistRole.FINANCIAL,
        criteria=["Identify payment timing"],
        applicability_guidance="Applies to payment clauses",
        requires_evidence=True,
    )


def record_for(finding: Finding) -> FindingRecord:
    return FindingRecord(
        finding_id=finding.finding_id,
        current_revision=1,
        current=finding,
    )


def review_state(document: Document | None = None, **overrides):
    doc = document or make_document()
    state = initial_review_state(doc, review_rules=[sample_rule("FIN-01")])
    state["classification"] = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Inline fictional services agreement.",
        evidence=[],
    )
    state.update(overrides)
    return state
