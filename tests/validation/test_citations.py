from __future__ import annotations

from contract_analysis.core.models import (
    Evidence,
    ExtractionStatus,
    FindingStatus,
    IssueType,
    Severity,
)
from contract_analysis.ingestion.lookup import ground_evidence
from contract_analysis.validation.citations import (
    validate_citations,
    validate_review_citations,
)
from tests.core.conftest import make_evidence, make_finding
from tests.validation.conftest import (
    make_document,
    make_pages_document,
    page_evidence,
    record_for,
    review_state,
)


def test_review_invalid_page_number() -> None:
    doc = make_document()
    ev = make_evidence(
        chunk_id="",
        page_number=9,
        exact_quote="Payment shall",
        start_offset=0,
        end_offset=13,
    )
    finding = make_finding("f1", with_evidence=False, status=FindingStatus.RISK_IDENTIFIED)
    finding = finding.model_copy(update={"evidence": [ev]})
    issues = validate_citations(review_state(doc, findings={"f1": record_for(finding)}))
    assert any(i.issue_type == IssueType.INVALID_CITATION for i in issues)


def _risk_finding(finding_id: str, evidence: list[Evidence], **updates):
    finding = make_finding(
        finding_id,
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=False,
    )
    payload = {"evidence": evidence, **updates}
    return finding.model_copy(update=payload)


def test_review_accurate_quotation() -> None:
    doc = make_pages_document(
        ["Section 4.1 Payment. The Client shall pay $10,000.00 within 30 days."]
    )
    quote = "The Client shall pay $10,000.00 within 30 days."
    ev = page_evidence(doc, quote, section_id="4.1")
    finding = _risk_finding("f_ok", [ev])
    issues = validate_review_citations(
        review_state(doc, findings={"f_ok": record_for(finding)})
    )
    assert issues == []


def test_review_incorrect_page_reference() -> None:
    doc = make_pages_document(
        [
            "Section 4.1 Notice. Either party may terminate with 30 days notice.",
            "Section 9.2 Notice. Either party may terminate with 90 days notice.",
        ]
    )
    quote = "Either party may terminate with 90 days notice."
    ev = Evidence(
        document_id=doc.document_id,
        page_number=1,
        section_id="9.2",
        exact_quote=quote,
        start_offset=0,
        end_offset=len(quote),
    )
    finding = _risk_finding("f_page", [ev])
    issues = validate_citations(review_state(doc, findings={"f_page": record_for(finding)}))
    assert any(
        i.issue_type == IssueType.INVALID_CITATION and "Incorrect page" in i.explanation
        for i in issues
    )
    assert any(i.finding_id == "f_page" for i in issues)


def test_review_altered_monetary_amount_rejected() -> None:
    doc = make_pages_document(
        ["Section 2. Fees. The Client shall pay $10,000.00 on signing."]
    )
    quote = "The Client shall pay $12,000.00 on signing."
    ev = Evidence(
        document_id=doc.document_id,
        page_number=1,
        exact_quote=quote,
        start_offset=0,
        end_offset=len(quote),
    )
    finding = _risk_finding("f_amt", [ev])
    issues = validate_review_citations(
        review_state(doc, findings={"f_amt": record_for(finding)})
    )
    assert any(
        i.issue_type == IssueType.INVALID_CITATION and "cannot be matched" in i.explanation
        for i in issues
    )


def test_review_whitespace_normalization_maps_to_source() -> None:
    page = "Section 3. Term.\nThis Agreement continues until\nDecember 31, 2026."
    doc = make_pages_document([page])
    quote = "This Agreement continues until December 31, 2026."
    grounded = ground_evidence(
        doc,
        Evidence(
            document_id=doc.document_id,
            page_number=1,
            exact_quote=quote,
            start_offset=0,
            end_offset=len(quote),
        ),
    )
    assert grounded is not None
    assert grounded.exact_quote == doc.pages[0].text[
        grounded.start_offset : grounded.end_offset
    ]
    assert "December 31, 2026." in grounded.exact_quote
    finding = _risk_finding("f_ws", [grounded])
    issues = validate_review_citations(
        review_state(doc, findings={"f_ws": record_for(finding)})
    )
    assert issues == []


def test_review_section_label_mismatch() -> None:
    doc = make_pages_document(
        [
            "Section 4.1 Payment. Fees are due in 30 days.\n"
            "Section 9.2 Termination. Either party may terminate for convenience."
        ]
    )
    quote = "Either party may terminate for convenience."
    ev = page_evidence(doc, quote, section_id="4.1")
    finding = _risk_finding("f_sec", [ev])
    issues = validate_review_citations(
        review_state(doc, findings={"f_sec": record_for(finding)})
    )
    assert any("Section metadata" in i.explanation for i in issues)


def test_review_duplicate_quotation_locations_are_ambiguous() -> None:
    sentence = "The parties shall keep Confidential Information secret."
    doc = make_pages_document([f"Section 1. {sentence}\nSection 8. {sentence}"])
    ev = Evidence(
        document_id=doc.document_id,
        page_number=1,
        exact_quote=sentence,
        start_offset=0,
        end_offset=len(sentence),
    )
    finding = _risk_finding("f_dup", [ev])
    issues = validate_review_citations(
        review_state(doc, findings={"f_dup": record_for(finding)})
    )
    assert any("multiple indistinguishable" in i.explanation for i in issues)
    assert any(i.requires_human_review for i in issues)


def test_review_multi_page_and_conflicting_clauses() -> None:
    doc = make_pages_document(
        [
            "Section 4.1 Notice. Either party may terminate with 30 days notice.",
            "Section 9.2 Notice. Either party may terminate with 90 days notice.",
        ]
    )
    first = page_evidence(
        doc,
        "Either party may terminate with 30 days notice.",
        page_number=1,
        section_id="4.1",
    )
    second = page_evidence(
        doc,
        "Either party may terminate with 90 days notice.",
        page_number=2,
        section_id="9.2",
    )
    finding = _risk_finding(
        "f_conflict",
        [first],
        conflicting_evidence=[second],
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.LOW,
    )
    issues = validate_review_citations(
        review_state(doc, findings={"f_conflict": record_for(finding)})
    )
    assert issues == []


def test_review_missing_attachment_and_unreadable_pages() -> None:
    doc = make_pages_document(
        [
            "Section 5. Fees. Rates are set out in Schedule B.",
            ("", ExtractionStatus.UNREADABLE),
        ]
    )
    quote = "Rates are set out in Schedule B."
    ev = page_evidence(doc, quote, section_id="5")
    finding = make_finding("f_miss", status=FindingStatus.MISSING).model_copy(
        update={
            "evidence": [ev],
            "missing_information": [
                "Schedule B is referenced but not present in the supplied PDF"
            ],
        }
    )
    issues = validate_review_citations(
        review_state(doc, findings={"f_miss": record_for(finding)})
    )
    assert any(i.issue_type == IssueType.EXTRACTION_FAILURE for i in issues)
    assert any(i.requires_human_review for i in issues)
    assert any("not definitive" in i.explanation.lower() or "incomplete" in i.explanation.lower() for i in issues)


def test_review_unreadable_cited_page() -> None:
    doc = make_pages_document(
        [
            "Section 1. Services. Provider shall perform the Services.",
            ("", ExtractionStatus.UNREADABLE),
        ]
    )
    quote = "Provider shall perform the Services."
    ev = Evidence(
        document_id=doc.document_id,
        page_number=2,
        exact_quote=quote,
        start_offset=0,
        end_offset=len(quote),
    )
    finding = _risk_finding("f_unread", [ev])
    issues = validate_review_citations(
        review_state(doc, findings={"f_unread": record_for(finding)})
    )
    assert any(i.issue_type == IssueType.EXTRACTION_FAILURE for i in issues)
    assert any("UNREADABLE" in i.explanation for i in issues)