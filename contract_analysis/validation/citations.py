"""Deterministic citation validation against extracted document text."""

from __future__ import annotations

from collections.abc import Iterable

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    Evidence,
    ExtractionStatus,
    Finding,
    FindingStatus,
    IssueType,
    ValidationIssue,
)
from contract_analysis.core.state import AnalysisState


def _iter_evidence(
    state: AnalysisState,
) -> Iterable[tuple[Evidence, str | None, Finding | None]]:
    classification = state.get("classification")
    if classification:
        for ev in classification.evidence:
            yield ev, None, None

    for assignment in (state.get("rule_assignments") or {}).values():
        for ev in assignment.supporting_evidence:
            yield ev, None, None

    for fid, record in (state.get("findings") or {}).items():
        for ev in record.current.evidence:
            yield ev, fid, record.current

    for vr in (state.get("verification_results") or {}).values():
        for ev in vr.additional_evidence:
            yield ev, vr.finding_id, None


def _chunk_index(state: AnalysisState) -> dict[str, object]:
    return {c.chunk_id: c for c in (state.get("clause_chunks") or [])}


def _page_index(state: AnalysisState) -> dict[int, object]:
    document = state.get("document")
    if not document:
        return {}
    return {p.page_number: p for p in document.pages}


def _span_in_chunk(ev: Evidence, chunk) -> bool:
    for span in chunk.source_spans:
        if span.page_number != ev.page_number:
            continue
        if span.start_offset <= ev.start_offset and span.end_offset >= ev.end_offset:
            return True
    return False


def _validate_single_evidence(
    ev: Evidence,
    *,
    finding_id: str | None,
    finding: Finding | None,
    state: AnalysisState,
    chunks: dict[str, object],
    pages: dict[int, object],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    document = state.get("document")
    issue_key = stable_id(
        "issue",
        "citation",
        ev.chunk_id,
        ev.page_number,
        ev.start_offset,
        ev.end_offset,
        finding_id or "none",
    )

    if document is None:
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.EXTRACTION_FAILURE,
                explanation="Cannot validate citation without a loaded document.",
                suggested_followup="Re-run ingestion for the contract PDF.",
                requires_human_review=True,
            )
        )
        return issues

    if ev.document_id != document.document_id:
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Evidence document_id {ev.document_id!r} does not match "
                    f"analysis document {document.document_id!r}."
                ),
                suggested_followup="Regenerate evidence using the analyzed document id.",
                requires_human_review=False,
            )
        )

    chunk = chunks.get(ev.chunk_id)
    if chunk is None:
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=f"Chunk {ev.chunk_id!r} does not exist in clause_chunks.",
                suggested_followup="Re-retrieve the clause chunk or correct chunk_id.",
                requires_human_review=False,
            )
        )
        return issues

    if ev.section_id != chunk.section_id:
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Cited section_id {ev.section_id!r} does not match chunk "
                    f"section {chunk.section_id!r}."
                ),
                related_chunk_ids=[ev.chunk_id],
                suggested_followup="Align section_id with the source chunk metadata.",
                requires_human_review=False,
            )
        )

    if ev.page_number not in chunk.page_numbers:
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Page {ev.page_number} is not within chunk {ev.chunk_id} pages."
                ),
                related_chunk_ids=[ev.chunk_id],
                suggested_followup="Correct page_number to a page covered by the chunk.",
                requires_human_review=False,
            )
        )

    page = pages.get(ev.page_number)
    if page is None:
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=f"Page {ev.page_number} is not present in the document.",
                suggested_followup="Use a valid one-based page number from extraction.",
                requires_human_review=False,
            )
        )
        return issues

    page_text = page.text
    if ev.end_offset > len(page_text):
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Offsets {ev.start_offset}:{ev.end_offset} exceed page "
                    f"{ev.page_number} text length {len(page_text)}."
                ),
                related_chunk_ids=[ev.chunk_id],
                suggested_followup="Re-anchor the quote to valid offsets in page text.",
                requires_human_review=False,
            )
        )
        return issues

    slice_text = page_text[ev.start_offset : ev.end_offset]
    if slice_text != ev.exact_quote:
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    "exact_quote does not match extracted page text at the cited offsets."
                ),
                related_chunk_ids=[ev.chunk_id],
                suggested_followup=(
                    "Quote the exact substring from the extracted page text without alteration."
                ),
                requires_human_review=False,
            )
        )

    if not _span_in_chunk(ev, chunk):
        issues.append(
            ValidationIssue(
                issue_id=issue_key,
                finding_id=finding_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    "Cited offsets are not contained in the chunk source_spans for this page."
                ),
                related_chunk_ids=[ev.chunk_id],
                suggested_followup="Select a span within the chunk's recorded source_spans.",
                requires_human_review=False,
            )
        )

    if page.extraction_status == ExtractionStatus.UNREADABLE and finding and finding.status == FindingStatus.MISSING:
        issues.append(
            ValidationIssue(
                issue_id=stable_id("issue", "unreadable_missing", finding.finding_id, ev.page_number),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id,
                issue_type=IssueType.EXTRACTION_FAILURE,
                explanation=(
                    f"MISSING finding cites unreadable page {ev.page_number}; "
                    "absence cannot be approved definitively."
                ),
                related_chunk_ids=[ev.chunk_id],
                suggested_followup=(
                    "Obtain readable extraction or mark conclusion as unresolved."
                ),
                requires_human_review=True,
            )
        )

    return issues


def _validate_missing_search_record(
    finding: Finding,
    state: AnalysisState,
) -> list[ValidationIssue]:
    if finding.status != FindingStatus.MISSING:
        return []
    has_search_record = bool(finding.missing_information) or bool(
        finding.related_chunk_ids
    )
    if has_search_record:
        return []
    return [
        ValidationIssue(
            issue_id=stable_id("issue", "missing_search", finding.finding_id),
            finding_id=finding.finding_id,
            rule_id=finding.rule_id,
            issue_type=IssueType.INCOMPLETE_ANALYSIS,
            explanation=(
                "MISSING finding lacks search record (missing_information or related chunks)."
            ),
            related_chunk_ids=list(finding.related_chunk_ids),
            suggested_followup=(
                "Record retrieval queries and covered clauses supporting the MISSING conclusion."
            ),
            requires_human_review=False,
        )
    ]


def _validate_missing_unreadable_pages(
    finding: Finding,
    state: AnalysisState,
) -> list[ValidationIssue]:
    if finding.status != FindingStatus.MISSING:
        return []
    pages = _page_index(state)
    unreadable_pages = [
        p.page_number
        for p in pages.values()
        if p.extraction_status == ExtractionStatus.UNREADABLE
    ]
    chunks = _chunk_index(state)
    related_pages = set()
    for cid in finding.related_chunk_ids:
        chunk = chunks.get(cid)
        if chunk:
            related_pages.update(chunk.page_numbers)
    overlap = related_pages.intersection(unreadable_pages)
    if not overlap and unreadable_pages and not finding.evidence:
        overlap = set(unreadable_pages)
    if not overlap:
        return []
    return [
        ValidationIssue(
            issue_id=stable_id("issue", "missing_unreadable", finding.finding_id),
            finding_id=finding.finding_id,
            rule_id=finding.rule_id,
            issue_type=IssueType.EXTRACTION_FAILURE,
            explanation=(
                f"MISSING provision claim may be unreliable; unreadable pages: "
                f"{sorted(overlap)}."
            ),
            related_chunk_ids=list(finding.related_chunk_ids),
            suggested_followup=(
                "Do not treat provision as absent until unreadable pages are recovered."
            ),
            requires_human_review=True,
        )
    ]


def validate_citations(state: AnalysisState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    chunks = _chunk_index(state)
    pages = _page_index(state)

    for ev, finding_id, finding in _iter_evidence(state):
        issues.extend(
            _validate_single_evidence(
                ev,
                finding_id=finding_id,
                finding=finding,
                state=state,
                chunks=chunks,
                pages=pages,
            )
        )

    for record in (state.get("findings") or {}).values():
        issues.extend(_validate_missing_search_record(record.current, state))
        issues.extend(_validate_missing_unreadable_pages(record.current, state))

    issues.sort(key=lambda i: i.issue_id)
    return issues