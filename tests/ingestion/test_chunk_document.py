from __future__ import annotations

from contract_analysis.core.ids import sha256_bytes
from contract_analysis.core.models import Document, ExtractionStatus, Page
from contract_analysis.ingestion.chunk_document import chunk_document, margin_line_keys


def _doc(*pages: str) -> Document:
    document_id = sha256_bytes(b"test-doc")
    page_models = [
        Page(page_number=i + 1, text=text, extraction_status=ExtractionStatus.COMPLETE)
        for i, text in enumerate(pages)
    ]
    return Document(
        document_id=document_id,
        filename="inline.txt",
        page_count=len(page_models),
        pages=page_models,
        extraction_warnings=[],
    )


def test_chunk_numbered_and_hierarchical_sections() -> None:
    text = (
        "1. Definitions\n"
        '"Confidential Information" means any non-public information.\n'
        "2. Payment\n"
        "2.1 Fees. The Client shall pay $5,000.50 upon execution.\n"
        "2.1.1 Taxes. Fees exclude applicable sales tax.\n"
        "3. Term\n"
        "This Agreement begins on January 1, 2025 and ends December 31, 2025."
    )
    chunks = chunk_document(_doc(text))
    section_ids = {c.section_id for c in chunks}
    assert "1" in section_ids
    assert "2.1" in section_ids
    assert "2.1.1" in section_ids
    assert "3" in section_ids

    payment = next(c for c in chunks if c.section_id == "2.1")
    assert payment.parent_section_id == "2"
    assert "2. Payment" in payment.text
    assert "$5,000.50" in payment.text
    assert payment.source_spans[0].start_offset >= 0


def test_chunk_article_and_section_aliases() -> None:
    text = (
        "ARTICLE IV\n"
        "General Provisions\n"
        "Section 4.2. Limitation of Liability. See Section 4.1 for caps.\n"
    )
    chunks = chunk_document(_doc(text))
    assert any(c.section_id == "Article IV" for c in chunks)
    liability = next(c for c in chunks if c.section_id == "4.2")
    assert "Limitation" in liability.heading or "Limitation" in liability.text
    assert "4.1" in liability.cross_references


def test_chunk_schedule_and_cross_page_continuation() -> None:
    page1 = "Schedule A\n1. Delivery timelines apply.\n"
    page2 = "Continued delivery obligations through fiscal year end.\n1.1 Late deliveries subject to Section 2.1 penalties.\n"
    chunks = chunk_document(_doc(page1, page2))
    assert any(c.section_id == "Schedule A" for c in chunks)
    section_one = next(c for c in chunks if c.section_id == "1")
    assert 1 in section_one.page_numbers and 2 in section_one.page_numbers
    nested = next(c for c in chunks if c.section_id == "1.1")
    assert nested.page_numbers == [2]


def test_chunk_lettered_subclause() -> None:
    text = "4.2(a) The indemnifying party shall defend claims.\n"
    chunks = chunk_document(_doc(text))
    assert any(c.section_id == "4.2(a)" for c in chunks)


def test_schedule_sentence_is_not_a_heading() -> None:
    text = (
        "5. Fees\n"
        "5.1 A written schedule is required before optional work begins.\n"
        "Schedule is required for every optional service.\n"
        "Schedule A. Optional rate card.\n"
    )
    chunks = chunk_document(_doc(text))
    assert not any(c.section_id.lower().startswith("schedule is") for c in chunks)
    assert any(c.section_id == "Schedule A" for c in chunks)


def test_margin_detection_for_search() -> None:
    header = "ACME MASTER AGREEMENT"
    page1 = f"{header}\n1. Services\nProvider performs services.\n"
    page2 = f"{header}\n2. Payment\nClient pays $1.00.\n"
    doc = _doc(page1, page2)
    headers, _footers = margin_line_keys(doc)
    assert any("acme master" in k for k in headers)


def test_wrapped_section_reference_not_new_section() -> None:
    text = (
        "16.3 The remedies are cumulative, subject to Section\n"
        "13. No contractual limitation period shorter than the statutory period is imposed.\n"
    )
    chunks = chunk_document(_doc(text))
    assert not any(c.section_id == "13" for c in chunks)
    sec = next(c for c in chunks if c.section_id == "16.3")
    assert "limitation period" in sec.text


def test_heading_only_parent_merged_into_first_child() -> None:
    text = (
        "7. Term, expiration and renewal\n"
        "7.1 The initial term starts on January 1, 2027 and ends December 31, 2027.\n"
        "7.2 The Agreement does not renew automatically.\n"
    )
    chunks = chunk_document(_doc(text))
    assert not any(c.section_id == "7" for c in chunks)
    first = next(c for c in chunks if c.section_id == "7.1")
    assert "Term, expiration and renewal" in first.text
    assert "January 1, 2027" in first.text