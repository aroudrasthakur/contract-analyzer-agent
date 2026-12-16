"""Deterministic PDF text extraction via PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from contract_analysis.core.ids import sha256_file
from contract_analysis.core.models import Document, ExtractionStatus, Page

_MIN_TEXT_CHARS = 32
_MIN_ALNUM_RATIO = 0.4


class PdfParseError(Exception):
    """Raised when a PDF cannot be opened or parsed."""


class ExtractionError(Exception):
    """Raised when no usable text could be extracted from the PDF."""


def _alnum_ratio(text: str) -> float:
    if not text:
        return 0.0
    alnum = sum(1 for c in text if c.isalnum())
    return alnum / len(text)


def _classify_page_text(text: str) -> ExtractionStatus:
    stripped = text.strip()
    if len(stripped) < _MIN_TEXT_CHARS:
        return ExtractionStatus.UNREADABLE
    if _alnum_ratio(stripped) < _MIN_ALNUM_RATIO:
        return ExtractionStatus.UNREADABLE
    if any(ord(c) < 32 and c not in "\t\n\r" for c in stripped):
        return ExtractionStatus.PARTIAL
    return ExtractionStatus.COMPLETE


def _extract_page_text(page: pymupdf.Page) -> str:
    try:
        blocks = page.get_text("blocks", sort=True)
    except Exception:
        return page.get_text(sort=True) or ""

    if not blocks:
        return page.get_text(sort=True) or ""

    lines: list[str] = []
    for block in blocks:
        if len(block) < 5:
            continue
        if block[6] != 0:
            continue
        block_text = str(block[4]).strip()
        if block_text:
            lines.append(block_text)
    if lines:
        return "\n".join(lines)
    return page.get_text(sort=True) or ""


def parse_pdf(path: str | Path) -> Document:
    """
    Extract page-level text from a PDF without OCR or summarization.

    Raises ``FileNotFoundError`` when the path is missing,
    ``PdfParseError`` for corrupt or password-protected files, and
    ``ExtractionError`` when every page is unreadable.
    """
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    document_id = sha256_file(str(pdf_path))
    filename = pdf_path.name
    warnings: list[str] = []

    try:
        doc = pymupdf.open(str(pdf_path))
    except pymupdf.FileDataError as exc:
        raise PdfParseError(f"Corrupt or invalid PDF: {pdf_path}") from exc
    except RuntimeError as exc:
        message = str(exc).lower()
        if "password" in message or "encrypted" in message:
            raise PdfParseError(f"Password-protected PDF: {pdf_path}") from exc
        raise PdfParseError(f"Failed to open PDF: {pdf_path}") from exc

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise PdfParseError(f"Password-protected PDF: {pdf_path}")

        page_count = doc.page_count
        if page_count < 1:
            raise PdfParseError(f"PDF has no pages: {pdf_path}")

        pages: list[Page] = []
        unreadable_count = 0

        for index in range(page_count):
            page_number = index + 1
            page = doc.load_page(index)
            raw_text = _extract_page_text(page)
            status = _classify_page_text(raw_text)

            if status == ExtractionStatus.UNREADABLE:
                unreadable_count += 1
                if not raw_text.strip():
                    warnings.append(
                        f"Page {page_number}: no extractable text (image-only or scanned)"
                    )
                else:
                    warnings.append(
                        f"Page {page_number}: text below quality threshold (possible scan)"
                    )
            elif status == ExtractionStatus.PARTIAL:
                warnings.append(f"Page {page_number}: partial extraction")

            pages.append(
                Page(
                    page_number=page_number,
                    text=raw_text,
                    extraction_status=status,
                )
            )

        if unreadable_count == page_count:
            raise ExtractionError(
                f"Extraction failed: all {page_count} page(s) are unreadable without OCR"
            )
        if unreadable_count > 0:
            warnings.append(
                f"{unreadable_count} of {page_count} page(s) marked UNREADABLE"
            )

        return Document(
            document_id=document_id,
            filename=filename,
            page_count=page_count,
            pages=pages,
            extraction_warnings=warnings,
        )
    finally:
        doc.close()