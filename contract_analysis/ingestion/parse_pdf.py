"""Deterministic PDF text extraction via PyMuPDF."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

import unicodedata

from contract_analysis.core.ids import sha256_bytes, sha256_file
from contract_analysis.core.models import (
    Document,
    ExtractionStatus,
    ExtractionWarning,
    Page,
)

_MIN_TEXT_CHARS = 32
_MIN_ALNUM_RATIO = 0.4

# Last-parse metadata keyed by document_id. Document has no metadata field
# (core is frozen); graph code can call ``pdf_metadata_for`` after parse.
_METADATA_BY_DOCUMENT_ID: dict[str, dict[str, str]] = {}


class PdfParseError(Exception):
    """Raised when a PDF cannot be opened or parsed."""


class ExtractionError(Exception):
    """Raised when no usable text could be extracted from the PDF."""


@dataclass(frozen=True)
class ParsedPdf:
    """Parse result including PDF metadata that cannot be stored on Document."""

    document: Document
    metadata: dict[str, str] = field(default_factory=dict)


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


PARSER_ID = "pymupdf"
PARSER_CONFIG = {
    "extractor": "get_text",
    "mode": "text",
    "sort": "true",
    "normalization": "nfc+lf",
}


def _normalize_extracted_text(text: str) -> str:
    """Keep wording and line breaks; normalize newlines and Unicode NFC."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", normalized)


def normalized_document_hash(pages: list[Page]) -> str:
    """Hash normalized page text with physical page boundaries preserved."""
    payload = "\n\n".join(f"[PAGE {page.page_number}]\n{page.text}" for page in pages)
    return sha256_bytes(payload.encode("utf-8"))


def _extract_page_text(page: pymupdf.Page) -> str:
    """Extract original page text, preserving line breaks and headings."""
    try:
        text = page.get_text("text", sort=True) or ""
    except Exception:
        text = ""
    if text.strip():
        return _normalize_extracted_text(text)

    try:
        blocks = page.get_text("blocks", sort=True)
    except Exception:
        return _normalize_extracted_text(page.get_text(sort=True) or "")

    if not blocks:
        return _normalize_extracted_text(page.get_text(sort=True) or "")

    lines: list[str] = []
    for block in blocks:
        if len(block) < 5:
            continue
        if block[6] != 0:
            continue
        block_text = str(block[4])
        if block_text.strip():
            lines.append(block_text.rstrip())
    if lines:
        return _normalize_extracted_text("\n".join(lines))
    return _normalize_extracted_text(page.get_text(sort=True) or "")


def _pdf_metadata(doc: pymupdf.Document) -> dict[str, str]:
    raw = doc.metadata or {}
    metadata: dict[str, str] = {}
    for key, value in raw.items():
        if value is None:
            continue
        text = str(value).strip()
        if text:
            metadata[str(key)] = text
    return metadata


def pdf_metadata_for(document_id: str) -> dict[str, str]:
    """Return metadata captured by the most recent parse of ``document_id``."""
    return dict(_METADATA_BY_DOCUMENT_ID.get(document_id, {}))


def _record_extraction(document: Document) -> None:
    """Record extraction outcomes through current observability APIs."""
    try:
        from contract_analysis.observability import record_event
        from contract_analysis.observability.summaries import document_summary

        record_event(
            "PDF Extraction",
            document_summary(document),
            jsonl_event_type="trace_event",
        )
    except Exception:
        return


def _warning(
    warnings: list[str],
    details: list[ExtractionWarning],
    *,
    code: str,
    message: str,
    page_number: int | None = None,
) -> None:
    warnings.append(message)
    details.append(
        ExtractionWarning(code=code, message=message, page_number=page_number)
    )


def parse_pdf_result(path: str | Path) -> ParsedPdf:
    """Parse a PDF and return the Document plus PDF metadata."""
    pdf_path = Path(path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    document_id = sha256_file(str(pdf_path))
    filename = pdf_path.name
    warnings: list[str] = []
    details: list[ExtractionWarning] = []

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

        metadata = _pdf_metadata(doc)
        pages: list[Page] = []
        unreadable_count = 0
        partial_count = 0

        for index in range(page_count):
            page_number = index + 1
            page = doc.load_page(index)
            raw_text = _extract_page_text(page)
            status = _classify_page_text(raw_text)

            if status == ExtractionStatus.UNREADABLE:
                unreadable_count += 1
                if not raw_text.strip():
                    _warning(
                        warnings,
                        details,
                        code="UNREADABLE_PAGE",
                        message=(
                            f"Page {page_number}: no extractable text "
                            "(image-only or scanned)"
                        ),
                        page_number=page_number,
                    )
                else:
                    _warning(
                        warnings,
                        details,
                        code="UNREADABLE_PAGE",
                        message=(
                            f"Page {page_number}: text below quality threshold "
                            "(possible scan)"
                        ),
                        page_number=page_number,
                    )
            elif status == ExtractionStatus.PARTIAL:
                partial_count += 1
                _warning(
                    warnings,
                    details,
                    code="PARTIAL_PAGE",
                    message=f"Page {page_number}: partial extraction",
                    page_number=page_number,
                )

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
            _warning(
                warnings,
                details,
                code="UNREADABLE_PAGES",
                message=f"{unreadable_count} of {page_count} page(s) marked UNREADABLE",
            )
        if partial_count > 0:
            _warning(
                warnings,
                details,
                code="PARTIAL_PAGES",
                message=f"{partial_count} of {page_count} page(s) marked PARTIAL",
            )

        document = Document(
            document_id=document_id,
            filename=filename,
            page_count=page_count,
            pages=pages,
            extraction_warnings=warnings,
            extraction_warning_details=details,
            normalized_content_hash=normalized_document_hash(pages),
            parser_id=PARSER_ID,
            parser_config=dict(PARSER_CONFIG),
        )
        _METADATA_BY_DOCUMENT_ID[document_id] = metadata
        _record_extraction(document)
        return ParsedPdf(document=document, metadata=metadata)
    finally:
        doc.close()


def parse_pdf(path: str | Path) -> Document:
    """
    Extract page-level text from a PDF without OCR or summarization.

    Raises ``FileNotFoundError`` when the path is missing,
    ``PdfParseError`` for corrupt or password-protected files, and
    ``ExtractionError`` when every page is unreadable.

    PDF metadata is retained via ``parse_pdf_result`` / ``pdf_metadata_for``
    because ``Document`` has no metadata field.
    """
    return parse_pdf_result(path).document
