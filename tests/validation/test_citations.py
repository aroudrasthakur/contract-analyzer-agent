from __future__ import annotations

from contract_analysis.core.models import FindingStatus, IssueType
from contract_analysis.validation import validate_citations
from tests.core.conftest import make_evidence
from tests.validation.conftest import (
    base_state,
    make_chunk,
    make_document,
    make_finding,
    record_for,
)


def test_invalid_page_number() -> None:
    ev = make_evidence(
        chunk_id="chunk_pay",
        page_number=9,
        exact_quote="Payment shall",
        start_offset=0,
        end_offset=13,
    )
    finding = make_finding("f1", with_evidence=False, status=FindingStatus.RISK_IDENTIFIED)
    finding = finding.model_copy(update={"evidence": [ev]})
    state = base_state(findings={"f1": record_for(finding)})
    issues = validate_citations(state)
    assert any(i.issue_type == IssueType.INVALID_CITATION for i in issues)


def test_fabricated_quotation() -> None:
    ev = make_evidence(
        chunk_id="chunk_pay",
        exact_quote="Fabricated text",
        start_offset=0,
        end_offset=15,
    )
    finding = make_finding("f1", with_evidence=False, status=FindingStatus.RISK_IDENTIFIED)
    finding = finding.model_copy(update={"evidence": [ev]})
    state = base_state(findings={"f1": record_for(finding)})
    issues = validate_citations(state)
    assert any(
        i.issue_type == IssueType.INVALID_CITATION
        and "exact_quote" in i.explanation
        for i in issues
    )


def test_incorrect_offsets() -> None:
    ev = make_evidence(
        chunk_id="chunk_pay",
        exact_quote="Wrong",
        start_offset=0,
        end_offset=5,
    )
    finding = make_finding("f1", with_evidence=False, status=FindingStatus.RISK_IDENTIFIED)
    finding = finding.model_copy(update={"evidence": [ev]})
    state = base_state(findings={"f1": record_for(finding)})
    issues = validate_citations(state)
    assert issues


def test_valid_quote_wrong_chunk_section() -> None:
    ev = make_evidence(
        chunk_id="chunk_other",
        section_id="sec_other",
        exact_quote="Payment shall",
        start_offset=0,
        end_offset=13,
    )
    from contract_analysis.core.models import ClauseChunk, SourceSpan
    from tests.core.conftest import DOC_ID, CLAUSE_TEXT

    other = ClauseChunk(
        chunk_id="chunk_other",
        document_id=DOC_ID,
        section_id="sec_other",
        heading="Other",
        text=CLAUSE_TEXT,
        page_numbers=[1],
        source_spans=[SourceSpan(page_number=1, start_offset=20, end_offset=len(CLAUSE_TEXT))],
    )
    finding = make_finding("f1", with_evidence=False, status=FindingStatus.RISK_IDENTIFIED)
    finding = finding.model_copy(update={"evidence": [ev]})
    state = base_state(
        clause_chunks=[make_chunk(), other],
        findings={"f1": record_for(finding)},
    )
    issues = validate_citations(state)
    assert any(
        i.issue_type == IssueType.INVALID_CITATION
        and "source_spans" in i.explanation
        for i in issues
    )


def test_missing_provision_unreadable_page_requires_review() -> None:
    doc = make_document(unreadable=True)
    chunk = make_chunk()
    finding = make_finding("f_missing", status=FindingStatus.MISSING)
    finding = finding.model_copy(
        update={
            "related_chunk_ids": [chunk.chunk_id],
            "missing_information": ["Searched payment sections"],
        }
    )
    state = base_state()
    state["document"] = doc
    state["clause_chunks"] = [chunk]
    state["findings"] = {"f_missing": record_for(finding)}
    issues = validate_citations(state)
    assert any(i.requires_human_review for i in issues)