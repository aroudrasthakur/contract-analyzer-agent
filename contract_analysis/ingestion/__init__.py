"""PDF ingestion, full-document text, and exact lookup helpers."""

from contract_analysis.core.interfaces import UnsupportedContractError
from contract_analysis.ingestion.full_text import (
    absence_claim_is_definitive,
    extraction_coverage,
    full_contract_text,
    model_context_window,
    require_full_context,
    usable_context_tokens,
)
from contract_analysis.ingestion.lookup import (
    find_exact_text,
    find_quote_matches,
    ground_evidence,
    locate_quote_offsets,
    lookup_page,
    section_consistent_with_source,
)
from contract_analysis.ingestion.parse_pdf import (
    ExtractionError,
    ParsedPdf,
    PdfParseError,
    parse_pdf,
    parse_pdf_result,
    pdf_metadata_for,
)

__all__ = [
    "ExtractionError",
    "ParsedPdf",
    "PdfParseError",
    "UnsupportedContractError",
    "absence_claim_is_definitive",
    "extraction_coverage",
    "find_exact_text",
    "find_quote_matches",
    "full_contract_text",
    "ground_evidence",
    "locate_quote_offsets",
    "lookup_page",
    "model_context_window",
    "parse_pdf",
    "parse_pdf_result",
    "pdf_metadata_for",
    "require_full_context",
    "section_consistent_with_source",
    "usable_context_tokens",
]
