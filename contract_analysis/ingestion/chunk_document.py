"""Clause-aware document chunking (deterministic, evidence-preserving)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    ClauseChunk,
    Document,
    ExtractionStatus,
    SourceSpan,
)

_SECTION_NUM = r"\d+(?:\.\d+)*(?:\([a-zA-Z0-9]+\))?"
_ROMAN = r"(?i:[IVXLCDM]+)"
_CROSS_REF = re.compile(
    rf"\b(?:Section|SECTION|§|Article|ARTICLE|Clause|clause)\s*"
    rf"({_SECTION_NUM}|{_ROMAN})\b",
    re.IGNORECASE,
)
_NOISE_HEADING = re.compile(r"^(page\s+\d+|\d+\s+of\s+\d+)$", re.IGNORECASE)
_HEADING_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            rf"^\s*(?:Article|ARTICLE)\s+({_ROMAN}|{_SECTION_NUM})\s*[\.:\-–—]?\s*(.*)$",
            re.IGNORECASE,
        ),
        "article",
    ),
    (
        re.compile(
            rf"^\s*(?:Section|SECTION|§)\s*({_SECTION_NUM})\s*[\.:\-–—]?\s*(.*)$",
            re.IGNORECASE,
        ),
        "section",
    ),
    (
        re.compile(
            r"^\s*(Schedule|SCHEDULE|Appendix|APPENDIX|Exhibit|EXHIBIT)\s+"
            r"([A-Za-z0-9]+)\s*[\.:\-–—]?\s*(.*)$",
        ),
        "appendix",
    ),
    (
        re.compile(
            rf"^\s*({_SECTION_NUM})\s+([A-Z].+)$",
        ),
        "decimal_title",
    ),
    (
        re.compile(
            rf"^\s*({_SECTION_NUM})[\.\):\-–—]\s*(.*)$",
        ),
        "decimal",
    ),
    (
        re.compile(
            rf"^\s*({_ROMAN})[\.\):\-–—]\s*(.*)$",
        ),
        "roman",
    ),
    (
        re.compile(r"^\s*([a-zA-Z])\)\s+(.+)$"),
        "letter",
    ),
]
_UNNUMBERED_HEADING = re.compile(r"^([A-Z][A-Z0-9\s,&\-]{2,60})\s*$")
_SCHEDULE_STOPWORDS = frozenset(
    {
        "is",
        "are",
        "the",
        "of",
        "and",
        "or",
        "to",
        "for",
        "be",
        "as",
        "in",
        "on",
        "if",
        "by",
        "with",
    }
)
_SCHEDULE_ID = re.compile(r"^(?:[A-Za-z]|\d{1,3}|[IVXLC]{1,6})$", re.IGNORECASE)

_DEFINITION_LINE = re.compile(
    r'^[\s"\u201c]?([A-Z][A-Za-z0-9\s/&\-]{0,80}?)[\s"\u201d]'
    r"(?:means|shall mean|has the meaning|refers to)\b",
    re.IGNORECASE,
)

_INTERNAL_COUNTER = 0


def _next_internal_id() -> str:
    global _INTERNAL_COUNTER
    _INTERNAL_COUNTER += 1
    return f"unnumbered_{_INTERNAL_COUNTER}"


@dataclass(frozen=True)
class _LineRecord:
    page_number: int
    start_offset: int
    end_offset: int
    text: str


@dataclass
class _Section:
    section_id: str
    heading: str
    parent_section_id: str | None
    lines: list[_LineRecord]


def _detect_repeated_margins(pages: list[tuple[int, str]]) -> tuple[set[str], set[str]]:
    from collections import Counter

    top_lines: Counter[str] = Counter()
    bottom_lines: Counter[str] = Counter()

    for _, text in pages:
        raw_lines = [ln.strip() for ln in text.splitlines()]
        nonempty = [ln for ln in raw_lines if ln]
        if not nonempty:
            continue
        for ln in nonempty[:2]:
            key = _normalize_noise_line(ln)
            if key and len(key) >= 4:
                top_lines[key] += 1
        for ln in nonempty[-2:]:
            key = _normalize_noise_line(ln)
            if key and len(key) >= 4:
                bottom_lines[key] += 1

    threshold = max(2, len(pages) // 2)
    headers = {k for k, v in top_lines.items() if v >= threshold}
    footers = {k for k, v in bottom_lines.items() if v >= threshold}
    return headers, footers


def _normalize_noise_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip().lower())


def _line_is_margin(line: str, headers: set[str], footers: set[str]) -> bool:
    key = _normalize_noise_line(line)
    if not key:
        return False
    return key in headers or key in footers


def _build_line_records(document: Document) -> list[_LineRecord]:
    readable = [
        (p.page_number, p.text)
        for p in document.pages
        if p.extraction_status != ExtractionStatus.UNREADABLE
    ]
    records: list[_LineRecord] = []
    for page_number, text in readable:
        offset = 0
        for raw_line in text.splitlines(keepends=True):
            line_body = raw_line.rstrip("\r\n")
            end = offset + len(line_body)
            records.append(
                _LineRecord(
                    page_number=page_number,
                    start_offset=offset,
                    end_offset=end,
                    text=raw_line,
                )
            )
            offset += len(raw_line)
    return records


def _parse_heading_line(line: str) -> tuple[str, str] | None:
    for pattern, kind in _HEADING_PATTERNS:
        m = pattern.match(line)
        if not m:
            continue
        if kind == "article":
            num = m.group(1)
            title = (m.group(2) or "").strip()
            return f"Article {num.upper() if re.fullmatch(_ROMAN, num, re.I) else num}", title
        if kind == "section":
            return m.group(1), (m.group(2) or "").strip()
        if kind == "appendix":
            label_id = m.group(2)
            if label_id.lower() in _SCHEDULE_STOPWORDS or not _SCHEDULE_ID.match(label_id):
                continue
            label = m.group(1).title()
            return f"{label} {label_id}", (m.group(3) or "").strip()
        if kind == "decimal_title":
            return m.group(1), m.group(2).strip()
        if kind == "decimal":
            return m.group(1), (m.group(2) or "").strip()
        if kind == "roman":
            return m.group(1).upper(), (m.group(2) or "").strip()
        if kind == "letter":
            return f"({m.group(1)})", m.group(2).strip()
    if _UNNUMBERED_HEADING.match(line) and not _NOISE_HEADING.match(line):
        return _next_internal_id(), line.strip()
    def_m = _DEFINITION_LINE.match(line)
    if def_m:
        term = def_m.group(1).strip()
        return stable_id("def", term), f'"{term}"'
    return None


def _line_continues_prior_section_reference(prev_line: str) -> bool:
    """Detect wrapped cross-references like 'subject to Section\\n13. No limitation'."""
    prev = prev_line.rstrip()
    return bool(re.search(r"\b(?:Section|Article|Clause)\s*$", prev, re.IGNORECASE))


def _section_is_heading_only(sec: _Section) -> bool:
    """True when a section contains only its own title line (no body text)."""
    nonempty = [ln.text.strip() for ln in sec.lines if ln.text.strip()]
    if len(nonempty) != 1:
        return False
    only = nonempty[0]
    parsed = _parse_heading_line(only)
    if parsed is None:
        return False
    return parsed[0] == sec.section_id


def _merge_heading_only_parents(sections: list[_Section]) -> list[_Section]:
    """Fold standalone section titles into their first subsection chunk."""
    if not sections:
        return sections
    merged: list[_Section] = []
    i = 0
    while i < len(sections):
        sec = sections[i]
        if (
            _section_is_heading_only(sec)
            and i + 1 < len(sections)
            and sections[i + 1].parent_section_id == sec.section_id
        ):
            child = sections[i + 1]
            child.lines = list(sec.lines) + list(child.lines)
            if sec.heading and (
                not child.heading or child.heading == child.section_id
            ):
                child.heading = sec.heading
            merged.append(child)
            i += 2
            continue
        merged.append(sec)
        i += 1
    return merged


def _parent_section_id(section_id: str) -> str | None:
    if section_id.startswith(("Article ", "Schedule ", "Appendix ", "Exhibit ")):
        return None
    if re.match(r"^\([a-zA-Z]\)$", section_id):
        return None
    if re.match(r"^[IVXLCDM]+$", section_id, re.IGNORECASE):
        return None
    if section_id.startswith("unnumbered_") or section_id.startswith("def_"):
        return None
    parts = section_id.split(".")
    if len(parts) > 1 and all(p.isdigit() for p in parts):
        return ".".join(parts[:-1])
    paren = re.match(r"^(\d+(?:\.\d+)*)\([a-zA-Z0-9]+\)$", section_id)
    if paren:
        return paren.group(1)
    return None


def _split_sections(records: list[_LineRecord]) -> list[_Section]:
    if not records:
        return []

    boundaries: list[tuple[int, str, str]] = []
    for idx, rec in enumerate(records):
        first_line = rec.text.splitlines()[0] if rec.text else ""
        parsed = _parse_heading_line(first_line.strip())
        if parsed and idx > 0:
            prev_lines = records[idx - 1].text.splitlines()
            prev_last = prev_lines[-1].strip() if prev_lines else ""
            if _line_continues_prior_section_reference(prev_last):
                parsed = None
        if parsed:
            sid, heading = parsed
            boundaries.append((idx, sid, heading or sid))

    if not boundaries:
        return [
            _Section(
                section_id="preamble",
                heading="Preamble",
                parent_section_id=None,
                lines=list(records),
            )
        ]

    sections: list[_Section] = []
    for pos, (start_idx, section_id, heading) in enumerate(boundaries):
        end_idx = boundaries[pos + 1][0] if pos + 1 < len(boundaries) else len(records)
        section_lines = records[start_idx:end_idx]
        if not section_lines:
            continue
        sections.append(
            _Section(
                section_id=section_id,
                heading=heading,
                parent_section_id=_parent_section_id(section_id),
                lines=section_lines,
            )
        )

    covered = {(ln.page_number, ln.start_offset) for sec in sections for ln in sec.lines}
    orphan = [r for r in records if (r.page_number, r.start_offset) not in covered]
    if orphan:
        if sections:
            sections[0].lines = orphan + sections[0].lines
        else:
            sections.append(
                _Section(
                    section_id="preamble",
                    heading="Preamble",
                    parent_section_id=None,
                    lines=orphan,
                )
            )
    return _merge_heading_only_parents(sections)


def _lines_to_text(lines: list[_LineRecord]) -> str:
    return "".join(ln.text for ln in lines).strip()


def _lines_to_spans(lines: list[_LineRecord]) -> tuple[list[int], list[SourceSpan]]:
    by_page: dict[int, list[_LineRecord]] = {}
    for ln in lines:
        by_page.setdefault(ln.page_number, []).append(ln)

    page_numbers: list[int] = []
    spans: list[SourceSpan] = []
    for page_number in sorted(by_page):
        page_lines = by_page[page_number]
        start = min(ln.start_offset for ln in page_lines)
        end = max(ln.end_offset for ln in page_lines)
        if end <= start:
            continue
        page_numbers.append(page_number)
        spans.append(
            SourceSpan(page_number=page_number, start_offset=start, end_offset=end)
        )
    return page_numbers, spans


def _extract_cross_references(text: str) -> list[str]:
    refs: list[str] = []
    seen: set[str] = set()
    for m in _CROSS_REF.finditer(text):
        raw = m.group(1).strip()
        canonical = raw.upper() if re.fullmatch(_ROMAN, raw, re.I) else raw
        if canonical not in seen:
            seen.add(canonical)
            refs.append(canonical)
    return refs


def chunk_document(document: Document) -> list[ClauseChunk]:
    """Split extracted pages into clause-level chunks with stable identifiers."""
    global _INTERNAL_COUNTER
    _INTERNAL_COUNTER = 0

    records = _build_line_records(document)
    if not records:
        return []

    sections = _split_sections(records)
    chunks: list[ClauseChunk] = []
    for section in sections:
        text = _lines_to_text(section.lines)
        if not text.strip():
            continue
        page_numbers, source_spans = _lines_to_spans(section.lines)
        if not source_spans:
            continue
        chunk_id = stable_id(
            "chunk",
            document.document_id,
            section.section_id,
            section.heading,
            text[:120],
        )
        chunks.append(
            ClauseChunk(
                chunk_id=chunk_id,
                document_id=document.document_id,
                section_id=section.section_id,
                heading=section.heading,
                parent_section_id=section.parent_section_id,
                text=text,
                page_numbers=page_numbers,
                source_spans=source_spans,
                cross_references=_extract_cross_references(text),
            )
        )
    return chunks


def margin_line_keys(document: Document) -> tuple[set[str], set[str]]:
    """Expose detected header/footer keys for retrieval BM25 exclusion."""
    readable = [
        (p.page_number, p.text)
        for p in document.pages
        if p.extraction_status != ExtractionStatus.UNREADABLE
    ]
    return _detect_repeated_margins(readable)


def body_text_for_search(document: Document) -> dict[int, str]:
    """Per-page text with reliable repeated header/footer lines removed for BM25."""
    readable = [
        (p.page_number, p.text)
        for p in document.pages
        if p.extraction_status != ExtractionStatus.UNREADABLE
    ]
    headers, footers = _detect_repeated_margins(readable)
    result: dict[int, str] = {}
    for page_number, text in readable:
        filtered = [
            line
            for line in text.splitlines()
            if not (line.strip() and _line_is_margin(line.strip(), headers, footers))
        ]
        result[page_number] = "\n".join(filtered)
    return result