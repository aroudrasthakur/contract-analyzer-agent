from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from contract_analysis.core.models import ExtractionStatus
from contract_analysis.core.ids import sha256_file
from contract_analysis.ingestion.parse_pdf import (
    ExtractionError,
    PdfParseError,
    parse_pdf,
)


def _write_text_pdf(path: Path, pages: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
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


def test_parse_pdf_not_a_pdf(tmp_path: Path) -> None:
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf file")
    with pytest.raises(PdfParseError):
        parse_pdf(bad)