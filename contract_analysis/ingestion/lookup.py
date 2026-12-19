"""Exact page and quotation lookup against original extracted text.

Page text is authoritative. Page markers in ``full_contract_text`` are
presentation only and are never searched here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from contract_analysis.core.models import (
    CitationMatchStatus,
    Document,
    Evidence,
    ExtractionStatus,
    Page,
)

_PAGE_MARKER = re.compile(r"\[PAGE\s+\d+\]", re.IGNORECASE)
_EXTRACTION_MARKER = re.compile(r"\[EXTRACTION\s+[A-Z]+\]", re.IGNORECASE)
_SECTION_HEADING = re.compile(
    r"(?im)^\s*(?:"
    r"(?:Section|SECTION|§|Article|ARTICLE|Clause|CLAUSE)\s+"
    r"([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)"
    r"|"
    r"(Schedule|SCHEDULE|Appendix|APPENDIX|Exhibit|EXHIBIT)\s+"
    r"([A-Za-z0-9]+)"
    r"|"
    r"(\d+(?:\.\d+)*)\b"
    r")"
)


@dataclass(frozen=True)
class QuoteMatch:
    """One occurrence of a quotation in original page text."""

    page_number: int
    start_offset: int
    end_offset: int
    page_slice: str
    normalized: bool


def strip_presentation_markers(text: str) -> str:
    """Remove page and extraction markers that are not part of original page text."""
    cleaned = _PAGE_MARKER.sub(" ", text or "")
    cleaned = _EXTRACTION_MARKER.sub(" ", cleaned)
    return cleaned.strip()


def collapse_whitespace(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space and map kept chars to source offsets."""
    out: list[str] = []
    origins: list[int] = []
    i = 0
    length = len(text)
    while i < length:
        if text[i].isspace():
            j = i + 1
            while j < length and text[j].isspace():
                j += 1
            if out and out[-1] != " ":
                out.append(" ")
                origins.append(i)
            i = j
            continue
        out.append(text[i])
        origins.append(i)
        i += 1
    return "".join(out), origins


def _page_by_number(document: Document, page_number: int) -> Page | None:
    if page_number < 1 or page_number > document.page_count:
        return None
    page = document.pages[page_number - 1]
    if page.page_number != page_number:
        return None
    return page


def lookup_page(document: Document, page_number: int) -> str:
    """Return original extracted text for one one-based page."""
    page = _page_by_number(document, page_number)
    if page is None:
        raise KeyError(f"page {page_number} is not in the document")
    return page.text


def _exact_matches(page_text: str, quote: str, page_number: int) -> list[QuoteMatch]:
    matches: list[QuoteMatch] = []
    start = 0
    while True:
        idx = page_text.find(quote, start)
        if idx < 0:
            break
        end = idx + len(quote)
        matches.append(
            QuoteMatch(
                page_number=page_number,
                start_offset=idx,
                end_offset=end,
                page_slice=page_text[idx:end],
                normalized=False,
            )
        )
        start = idx + 1
    return matches


def _normalized_matches(page_text: str, quote: str, page_number: int) -> list[QuoteMatch]:
    collapsed_page, origins = collapse_whitespace(page_text)
    collapsed_quote, _ = collapse_whitespace(quote.strip())
    collapsed_quote = collapsed_quote.strip()
    if not collapsed_quote or not origins:
        return []
    matches: list[QuoteMatch] = []
    start = 0
    while True:
        pos = collapsed_page.find(collapsed_quote, start)
        if pos < 0:
            break
        last = pos + len(collapsed_quote) - 1
        if last >= len(origins):
            break
        src_start = origins[pos]
        src_end = origins[last] + 1
        if src_end > src_start:
            matches.append(
                QuoteMatch(
                    page_number=page_number,
                    start_offset=src_start,
                    end_offset=src_end,
                    page_slice=page_text[src_start:src_end],
                    normalized=True,
                )
            )
        start = pos + 1
    return matches


_MIN_RECOVERED_QUOTE = 16
_ABSENCE_COMMENTARY = re.compile(
    r"\b(?:no|not|without)\b.+\b(?:found|present|language|section|clause)\b",
    re.IGNORECASE,
)


def recover_citation_matches(
    document: Document,
    citation: str,
    *,
    page_number: int | None = None,
) -> list[QuoteMatch]:
    """
    Recover verbatim page spans embedded in a noisy reviewer citation.

    Direct unique matches are returned first. Otherwise the longest unique
    original-page slices contained in the citation are recovered. Absence
    commentary with no source span yields no matches.
    """
    cleaned = strip_presentation_markers(citation)
    cleaned = cleaned.strip().strip("\"'`")
    if not cleaned:
        return []
    direct = find_quote_matches(document, cleaned, page_number=page_number)
    if len(direct) == 1:
        return direct
    if not direct and page_number is not None:
        direct = find_quote_matches(document, cleaned)
        if len(direct) == 1:
            return direct

    pages = list(document.pages)
    preferred = _page_by_number(document, page_number) if page_number else None
    if preferred is not None:
        pages = [preferred, *[page for page in pages if page.page_number != preferred.page_number]]

    remaining = cleaned
    recovered: list[QuoteMatch] = []
    seen: set[tuple[int, int, int]] = set()
    for _ in range(6):
        best: QuoteMatch | None = None
        for page in pages:
            if page.extraction_status == ExtractionStatus.UNREADABLE and not page.text:
                continue
            candidate = _longest_contained_match(remaining, page.text, page.page_number)
            if candidate is None:
                continue
            unique = find_quote_matches(
                document, candidate.page_slice, page_number=candidate.page_number
            )
            if len(unique) != 1:
                continue
            if best is None or len(candidate.page_slice) > len(best.page_slice):
                best = unique[0]
        if best is None:
            break
        key = (best.page_number, best.start_offset, best.end_offset)
        if key in seen:
            break
        seen.add(key)
        recovered.append(best)
        remaining = remaining.replace(best.page_slice, " ")
        collapsed_slice, _ = collapse_whitespace(best.page_slice)
        if collapsed_slice:
            remaining = remaining.replace(collapsed_slice, " ")
    return recovered


def citation_is_absence_commentary(citation: str) -> bool:
    """Return True when a citation is reviewer commentary rather than source text."""
    text = strip_presentation_markers(citation)
    return bool(_ABSENCE_COMMENTARY.search(text))


def _longest_contained_match(
    citation: str,
    page_text: str,
    page_number: int,
) -> QuoteMatch | None:
    collapsed_page, origins = collapse_whitespace(page_text)
    collapsed_citation, _ = collapse_whitespace(citation)
    if not collapsed_page or not collapsed_citation or not origins:
        return None
    max_len = min(len(collapsed_page), len(collapsed_citation))
    for length in range(max_len, _MIN_RECOVERED_QUOTE - 1, -1):
        for start in range(0, len(collapsed_page) - length + 1):
            piece = collapsed_page[start : start + length].strip()
            if len(piece) < _MIN_RECOVERED_QUOTE:
                continue
            if piece not in collapsed_citation:
                continue
            lead = collapsed_page[start : start + length].find(piece)
            src_start_idx = start + max(lead, 0)
            src_end_idx = src_start_idx + len(piece) - 1
            if src_end_idx >= len(origins):
                continue
            src_start = origins[src_start_idx]
            src_end = origins[src_end_idx] + 1
            if src_end <= src_start:
                continue
            return QuoteMatch(
                page_number=page_number,
                start_offset=src_start,
                end_offset=src_end,
                page_slice=page_text[src_start:src_end],
                normalized=True,
            )
    return None


def find_quote_matches(
    document: Document,
    quote: str,
    *,
    page_number: int | None = None,
) -> list[QuoteMatch]:
    """
    Locate ``quote`` in original page text.

    Exact substring matches are preferred. If none exist, whitespace-normalized
    matches are returned and mapped back to original offsets. Material wording
    changes are not treated as matches.
    """
    quote = strip_presentation_markers(quote)
    if not quote or not quote.strip():
        return []
    pages = document.pages
    if page_number is not None:
        page = _page_by_number(document, page_number)
        pages = [page] if page is not None else []

    exact: list[QuoteMatch] = []
    for page in pages:
        if page.extraction_status == ExtractionStatus.UNREADABLE and not page.text:
            continue
        exact.extend(_exact_matches(page.text, quote, page.page_number))
    if exact:
        return exact

    normalized: list[QuoteMatch] = []
    for page in pages:
        if page.extraction_status == ExtractionStatus.UNREADABLE and not page.text:
            continue
        normalized.extend(_normalized_matches(page.text, quote, page.page_number))
    return normalized


def locate_quote_offsets(
    document: Document,
    *,
    page_number: int,
    exact_quote: str,
) -> tuple[int, int] | None:
    """
    Return offsets for a unique quotation on one page.

    Multiple indistinguishable matches return ``None`` so callers cannot
    silently pick an occurrence.
    """
    matches = find_quote_matches(document, exact_quote, page_number=page_number)
    if len(matches) != 1:
        return None
    match = matches[0]
    return match.start_offset, match.end_offset


def find_exact_text(document: Document, query: str) -> list[Evidence]:
    """Return every unique exact or whitespace-normalized match as Evidence."""
    evidence: list[Evidence] = []
    for match in find_quote_matches(document, query):
        evidence.append(
            Evidence(
                document_id=document.document_id,
                page_number=match.page_number,
                exact_quote=match.page_slice,
                start_offset=match.start_offset,
                end_offset=match.end_offset,
                citation_match=CitationMatchStatus.EXACT,
            )
        )
    return evidence


def ground_evidence(document: Document, evidence: Evidence) -> Evidence | None:
    """
    Replace a uniquely located quotation with the original page slice.

    Returns ``None`` when the location is missing, unreadable, or ambiguous.
    """
    page = _page_by_number(document, evidence.page_number)
    if page is None:
        return None
    if page.extraction_status == ExtractionStatus.UNREADABLE:
        return None
    if (
        0 <= evidence.start_offset < evidence.end_offset <= len(page.text)
        and page.text[evidence.start_offset : evidence.end_offset] == evidence.exact_quote
    ):
        return evidence.model_copy(
            update={"citation_match": CitationMatchStatus.EXACT}
        )
    matches = find_quote_matches(
        document, evidence.exact_quote, page_number=evidence.page_number
    )
    if len(matches) != 1:
        return None
    match = matches[0]
    return Evidence(
        document_id=document.document_id,
        chunk_id=evidence.chunk_id,
        section_id=evidence.section_id,
        page_number=match.page_number,
        exact_quote=match.page_slice,
        start_offset=match.start_offset,
        end_offset=match.end_offset,
        citation_match=CitationMatchStatus.EXACT,
    )


def _normalize_section_id(section_id: str) -> str:
    value = section_id.strip()
    value = re.sub(
        r"^(?:Section|SECTION|§|Article|ARTICLE|Clause|CLAUSE)\s+",
        "",
        value,
        flags=re.IGNORECASE,
    )
    return value.strip().rstrip(".:")


def section_headings_on_page(page_text: str) -> list[tuple[int, str]]:
    """Return (offset, normalized section id) headings found in page text."""
    headings: list[tuple[int, str]] = []
    for match in _SECTION_HEADING.finditer(page_text):
        if match.group(1):
            headings.append((match.start(), match.group(1)))
        elif match.group(2) and match.group(3):
            label = f"{match.group(2).title()} {match.group(3)}"
            headings.append((match.start(), label))
        elif match.group(4):
            headings.append((match.start(), match.group(4)))
    return headings


def section_consistent_with_source(
    document: Document,
    *,
    page_number: int,
    start_offset: int,
    section_id: str,
) -> bool:
    """
    Return True when ``section_id`` is empty or appears consistent with source.

    Consistency uses headings on the cited page at or before the quotation, or
    the same label appearing in the quoted span / nearby page text. This is
    not a clause index.
    """
    if not section_id.strip():
        return True
    page = _page_by_number(document, page_number)
    if page is None:
        return False
    wanted = _normalize_section_id(section_id)
    if not wanted:
        return True
    page_text = page.text
    headings = section_headings_on_page(page_text)
    preceding = [hid for offset, hid in headings if offset <= start_offset]
    if preceding:
        current = _normalize_section_id(preceding[-1])
        if current.lower() == wanted.lower():
            return True
        if wanted.lower() in current.lower() or current.lower() in wanted.lower():
            return True
        return False
    window_start = max(0, start_offset - 240)
    window = page_text[window_start : min(len(page_text), start_offset + 80)]
    if re.search(
        rf"(?i)\b(?:Section|Article|Clause|Schedule|Appendix|Exhibit)\s+{re.escape(wanted)}\b",
        window,
    ):
        return True
    return False
