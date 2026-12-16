"""Fixtures for validation tests."""

from __future__ import annotations

from contract_analysis.core.models import (
    ClauseChunk,
    ContractClassification,
    ContractType,
    Confidence,
    Document,
    ExtractionStatus,
    Finding,
    FindingRecord,
    FindingStatus,
    IssueType,
    Page,
    ReviewRule,
    RuleAssignment,
    Severity,
    SourceSpan,
    SpecialistRole,
    ValidationIssue,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.state import initial_state
from tests.core.conftest import DOC_ID, CLAUSE_TEXT, make_evidence, make_finding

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


def make_chunk(
    chunk_id: str = "chunk_pay",
    *,
    text: str = CLAUSE_TEXT,
    section_id: str = "sec_payment",
) -> ClauseChunk:
    span = SourceSpan(page_number=1, start_offset=0, end_offset=len(text))
    return ClauseChunk(
        chunk_id=chunk_id,
        document_id=DOC_ID,
        section_id=section_id,
        heading="Payment",
        text=text,
        page_numbers=[1],
        source_spans=[span],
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


def base_state(**overrides):
    doc = make_document()
    chunk = make_chunk()
    rules = [sample_rule("FIN-01"), sample_rule("GEN-01")]
    state = initial_state(doc, review_rules=rules)
    state["clause_chunks"] = [chunk]
    state["classification"] = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Inline fictional services agreement.",
        evidence=[],
    )
    state["rule_assignments"] = {
        "FIN-01": RuleAssignment(
            rule_id="FIN-01",
            applicable=True,
            applicability_reason="Payment clause present.",
            initial_chunk_ids=[chunk.chunk_id],
        ),
        "GEN-01": RuleAssignment(
            rule_id="GEN-01",
            applicable=True,
            applicability_reason="Mandatory general rule.",
            initial_chunk_ids=[chunk.chunk_id],
        ),
    }
    state.update(overrides)
    return state


def record_for(finding: Finding) -> FindingRecord:
    return FindingRecord(
        finding_id=finding.finding_id,
        current_revision=1,
        current=finding,
    )