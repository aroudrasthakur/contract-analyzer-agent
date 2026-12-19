from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from contract_analysis.core.ids import sha256_bytes, sha256_file
from contract_analysis.core.interfaces import UnsupportedContractError
from contract_analysis.core.models import Document, ExtractionStatus, Page
from contract_analysis.ingestion.full_text import (
    absence_claim_is_definitive,
    full_contract_text,
    require_full_context,
)
from contract_analysis.ingestion.parse_pdf import (
    ExtractionError,
    PdfParseError,
    parse_pdf,
    parse_pdf_result,
    pdf_metadata_for,
)


def _write_text_pdf(path: Path, pages: list[str], *, metadata: dict | None = None) -> None:
    doc = pymupdf.open()
    if metadata:
        doc.set_metadata(metadata)
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 720), text, fontsize=11)
    doc.save(path)
    doc.close()


def test_parse_pdf_happy_path(tmp_path: Path) -> None:
    body = (
        "1. Payment. The Client shall pay $10,000.00 within 30 days.\n"
        "2. Term. This Agreement continues until December 31, 2026."
    )
    pdf_path = tmp_path / "contract.pdf"
    _write_text_pdf(pdf_path, [body])

    document = parse_pdf(pdf_path)
    assert document.filename == "contract.pdf"
    assert document.document_id == sha256_file(str(pdf_path))
    assert document.page_count == 1
    assert document.pages[0].page_number == 1
    assert document.pages[0].extraction_status == ExtractionStatus.COMPLETE
    assert "$10,000.00" in document.pages[0].text
    assert "December 31, 2026" in document.pages[0].text


def test_parse_pdf_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        parse_pdf(tmp_path / "missing.pdf")


def test_parse_pdf_image_only_raises_extraction_error(tmp_path: Path) -> None:
    doc = pymupdf.open()
    doc.new_page()
    path = tmp_path / "scan.pdf"
    doc.save(path)
    doc.close()

    with pytest.raises(ExtractionError):
        parse_pdf(path)


def test_parse_pdf_partial_page_warning(tmp_path: Path) -> None:
    good = "Section 1. Services. Provider shall deliver the Services."
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), good, fontsize=11)
    doc.new_page()
    path = tmp_path / "mixed.pdf"
    doc.save(path)
    doc.close()

    document = parse_pdf(path)
    assert document.page_count == 2
    assert any(p.extraction_status == ExtractionStatus.UNREADABLE for p in document.pages)
    assert document.extraction_warnings
    assert document.extraction_warning_details
    assert any(w.page_number == 2 for w in document.extraction_warning_details)
    assert absence_claim_is_definitive(document) is False


def test_parse_pdf_not_a_pdf(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf file")
    with pytest.raises(PdfParseError):
        parse_pdf(bad)


def test_parse_pdf_preserves_line_breaks_and_metadata(tmp_path: Path) -> None:
    body = (
        "Section 1. Definitions\n"
        '"Confidential Information" means non-public information.\n'
        "Schedule A\n"
        "Delivery dates apply."
    )
    pdf_path = tmp_path / "structured.pdf"
    _write_text_pdf(
        pdf_path,
        [body],
        metadata={"title": "Fictional MSA", "author": "Example Corp"},
    )
    parsed = parse_pdf_result(pdf_path)
    text = parsed.document.pages[0].text
    assert "Section 1. Definitions" in text
    assert "Confidential Information" in text
    assert "Schedule A" in text
    assert "\n" in text
    assert parsed.metadata.get("title") == "Fictional MSA"
    assert pdf_metadata_for(parsed.document.document_id).get("author") == "Example Corp"


def test_full_contract_text_uses_page_markers_without_changing_source() -> None:
    document = Document(
        document_id=sha256_bytes(b"full-text-doc"),
        filename="inline.pdf",
        page_count=2,
        pages=[
            Page(
                page_number=1,
                text="Section 4.1 Thirty (30) days notice.",
                extraction_status=ExtractionStatus.COMPLETE,
            ),
            Page(
                page_number=2,
                text="Section 9.2 Ninety (90) days notice.",
                extraction_status=ExtractionStatus.COMPLETE,
            ),
        ],
    )
    marked = full_contract_text(document)
    assert "[PAGE 1]" in marked
    assert "[PAGE 2]" in marked
    assert "Section 4.1 Thirty (30) days notice." in marked
    assert document.pages[0].text == "Section 4.1 Thirty (30) days notice."
    require_full_context(document, model="gpt-4.1-mini")


def test_require_full_context_rejects_oversized_contract() -> None:
    huge = "Payment obligation. " * 4000
    document = Document(
        document_id=sha256_bytes(b"huge-doc"),
        filename="huge.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text=huge,
                extraction_status=ExtractionStatus.COMPLETE,
            )
        ],
    )
    with pytest.raises(UnsupportedContractError):
        require_full_context(document, model="gpt-4")


def test_unreadable_page_marker_exposed_in_full_text() -> None:
    document = Document(
        document_id=sha256_bytes(b"partial-doc"),
        filename="mixed.pdf",
        page_count=2,
        pages=[
            Page(
                page_number=1,
                text="Section 1. Readable services clause with enough text.",
                extraction_status=ExtractionStatus.COMPLETE,
            ),
            Page(
                page_number=2,
                text="",
                extraction_status=ExtractionStatus.UNREADABLE,
            ),
        ],
    )
    marked = full_contract_text(document)
    assert "[PAGE 2]" in marked
    assert "UNREADABLE" in marked
    assert absence_claim_is_definitive(document) is False