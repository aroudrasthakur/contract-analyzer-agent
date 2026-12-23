"""Deterministic citation validation against extracted document text."""

from __future__ import annotations

from collections.abc import Iterable

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    CitationMatchStatus,
    Document,
    Evidence,
    ExtractionStatus,
    Finding,
    FindingStatus,
    IssueType,
    Page,
    ValidationIssue,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.ingestion.full_text import extraction_coverage
from contract_analysis.ingestion.lookup import (
    find_quote_matches,
    section_consistent_with_source,
)


def _page_index_from_document(document: Document | None) -> dict[int, Page]:
    if not document:
        return {}
    return {p.page_number: p for p in document.pages}



def _quote_preview(quote: str, limit: int = 80) -> str:
    compact = " ".join(quote.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 3] + "..."


def _evidence_ref(ev: Evidence) -> str:
    return (
        f"page={ev.page_number} offsets={ev.start_offset}:{ev.end_offset} "
        f"section={ev.section_id or '-'} quote={_quote_preview(ev.exact_quote)!r}"
    )


def _issue(
    *,
    finding_id: str | None,
    rule_id: str | None,
    issue_type: IssueType,
    explanation: str,
    suggested_followup: str,
    requires_human_review: bool,
    key_parts: tuple[object, ...],
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=stable_id("issue", "review_citation", *key_parts),
        finding_id=finding_id,
        rule_id=rule_id,
        issue_type=issue_type,
        explanation=explanation,
        suggested_followup=suggested_followup,
        requires_human_review=requires_human_review,
    )


def _iter_review_evidence(
    state: ReviewState,
) -> Iterable[tuple[Evidence, str | None, str | None, Finding | None]]:
    classification = state.get("classification")
    if classification:
        for ev in classification.evidence:
            yield ev, None, None, None

    for assignment in (state.get("rule_applicability") or {}).values():
        for ev in assignment.supporting_evidence:
            yield ev, None, assignment.rule_id, None

    for fid, record in (state.get("findings") or {}).items():
        finding = record.current
        for ev in (
            *finding.evidence,
            *finding.related_evidence,
            *finding.conflicting_evidence,
        ):
            yield ev, fid, finding.rule_id, finding
        for assessment in finding.criterion_assessments:
            for ev in assessment.supporting_evidence:
                yield ev, fid, finding.rule_id, finding
        for calc in finding.calculation_records:
            for ev in calc.supporting_evidence:
                yield ev, fid, finding.rule_id, finding

    for vr in (state.get("verification_results") or {}).values():
        for ev in vr.additional_evidence:
            yield ev, vr.finding_id, None, None


def _offsets_match_page(page: Page, ev: Evidence) -> bool:
    if ev.end_offset > len(page.text) or ev.start_offset < 0:
        return False
    return page.text[ev.start_offset : ev.end_offset] == ev.exact_quote


def _validate_review_evidence(
    ev: Evidence,
    *,
    document: Document,
    finding_id: str | None,
    rule_id: str | None,
    finding: Finding | None,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    pages = _page_index_from_document(document)
    ref = _evidence_ref(ev)
    key_base = (
        finding_id or "none",
        ev.page_number,
        ev.start_offset,
        ev.end_offset,
        ev.exact_quote[:64],
    )

    if ev.document_id != document.document_id:
        issues.append(
            _issue(
                finding_id=finding_id,
                rule_id=rule_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Evidence {ref} uses document_id {ev.document_id!r}, which does "
                    f"not match the analyzed document."
                ),
                suggested_followup=(
                    "Correct the citation to the analyzed document identifier. "
                    "Correction required."
                ),
                requires_human_review=False,
                key_parts=(*key_base, "document_id"),
            )
        )

    page = pages.get(ev.page_number)
    if page is None:
        issues.append(
            _issue(
                finding_id=finding_id,
                rule_id=rule_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Cited page {ev.page_number} does not exist. Evidence {ref}."
                ),
                suggested_followup=(
                    f"Expected a one-based page in 1..{document.page_count}. "
                    "Correct the page number. Correction required."
                ),
                requires_human_review=False,
                key_parts=(*key_base, "missing_page"),
            )
        )
        return issues

    if page.extraction_status == ExtractionStatus.UNREADABLE:
        issues.append(
            _issue(
                finding_id=finding_id,
                rule_id=rule_id,
                issue_type=IssueType.EXTRACTION_FAILURE,
                explanation=(
                    f"Page {ev.page_number} has no usable extracted text "
                    f"(UNREADABLE). Evidence {ref} cannot be verified against source."
                ),
                suggested_followup=(
                    "Do not treat this citation as verified. Further review is required "
                    "because the page could contain the cited provision."
                ),
                requires_human_review=True,
                key_parts=(*key_base, "unreadable_page"),
            )
        )
        return issues

    if _offsets_match_page(page, ev):
        if ev.section_id and not section_consistent_with_source(
            document,
            page_number=ev.page_number,
            start_offset=ev.start_offset,
            section_id=ev.section_id,
        ):
            issues.append(
                _issue(
                    finding_id=finding_id,
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_CITATION,
                    explanation=(
                        f"Section metadata {ev.section_id!r} is not consistent with "
                        f"source text near the quotation. Evidence {ref}."
                    ),
                    suggested_followup=(
                        "Correct section_id to the heading that actually contains "
                        "this quotation, or leave section_id empty. Correction required."
                    ),
                    requires_human_review=False,
                    key_parts=(*key_base, "section_mismatch"),
                )
            )
        return issues

    page_matches = find_quote_matches(
        document, ev.exact_quote, page_number=ev.page_number
    )
    other_matches = [
        match
        for match in find_quote_matches(document, ev.exact_quote)
        if match.page_number != ev.page_number
    ]

    if len(page_matches) > 1:
        locations = ", ".join(
            f"{m.start_offset}:{m.end_offset}" for m in page_matches
        )
        issues.append(
            _issue(
                finding_id=finding_id,
                rule_id=rule_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Quotation matches multiple indistinguishable locations on page "
                    f"{ev.page_number} ({locations}). Location is uncertain. Evidence {ref}."
                ),
                suggested_followup=(
                    "Cite a longer unique quotation or supply offsets that identify "
                    "one occurrence. Do not assume a location. Correction required."
                ),
                requires_human_review=True,
                key_parts=(*key_base, "ambiguous"),
            )
        )
        return issues

    if len(page_matches) == 1:
        match = page_matches[0]
        issues.append(
            _issue(
                finding_id=finding_id,
                rule_id=rule_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Cited offsets do not match the unique source location of the "
                    f"quotation. Evidence {ref}."
                ),
                suggested_followup=(
                    f"Expected page {match.page_number} offsets "
                    f"{match.start_offset}:{match.end_offset} and the original page "
                    f"slice as exact_quote. Correction required. "
                    f"citation_match would be {CitationMatchStatus.NOT_FOUND.value} "
                    "until offsets are corrected."
                ),
                requires_human_review=False,
                key_parts=(*key_base, "offset_mismatch"),
            )
        )
        return issues

    if other_matches:
        pages_found = sorted({m.page_number for m in other_matches})
        issues.append(
            _issue(
                finding_id=finding_id,
                rule_id=rule_id,
                issue_type=IssueType.INVALID_CITATION,
                explanation=(
                    f"Quotation was not found on cited page {ev.page_number} but "
                    f"appears on page(s) {pages_found}. Incorrect page reference. "
                    f"Evidence {ref}."
                ),
                suggested_followup=(
                    f"Expected source page(s) {pages_found}. Correct page_number and "
                    "offsets. Correction required."
                ),
                requires_human_review=False,
                key_parts=(*key_base, "wrong_page"),
            )
        )
        return issues

    issues.append(
        _issue(
            finding_id=finding_id,
            rule_id=rule_id,
            issue_type=IssueType.INVALID_CITATION,
            explanation=(
                f"Quotation cannot be matched to original page text. Material wording "
                f"changes, altered amounts or dates, and paraphrases are rejected. "
                f"Evidence {ref}."
            ),
            suggested_followup=(
                "Replace the quotation with exact contractual language from the "
                "extracted page. Correction required. "
                f"citation_match={CitationMatchStatus.NOT_FOUND.value}."
            ),
            requires_human_review=False,
            key_parts=(*key_base, "not_found"),
        )
    )
    if finding and finding.status == FindingStatus.MISSING:
        if page.extraction_status != ExtractionStatus.COMPLETE:
            issues.append(
                _issue(
                    finding_id=finding.finding_id,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.EXTRACTION_FAILURE,
                    explanation=(
                        f"MISSING finding cites page {ev.page_number} whose extraction "
                        f"is {page.extraction_status.value}; absence is not definitive."
                    ),
                    suggested_followup=(
                        "Limit the absence claim to the supplied extractable text and "
                        "request further review."
                    ),
                    requires_human_review=True,
                    key_parts=(*key_base, "missing_incomplete_page"),
                )
            )
    return issues


def _validate_review_missing_finding(
    finding: Finding,
    document: Document,
) -> list[ValidationIssue]:
    if finding.status != FindingStatus.MISSING:
        return []
    issues: list[ValidationIssue] = []
    coverage = extraction_coverage(document)
    if not finding.evidence and not finding.missing_information:
        issues.append(
            _issue(
                finding_id=finding.finding_id,
                rule_id=finding.rule_id,
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation=(
                    "MISSING finding lacks evidence explaining why the information "
                    "was expected and lacks a recorded absence scope."
                ),
                suggested_followup=(
                    "Cite the clause that refers to the missing item and record "
                    "whether the claim is limited to the supplied document. "
                    "Correction required."
                ),
                requires_human_review=False,
                key_parts=(finding.finding_id, "missing_basis"),
            )
        )
    if not coverage["absence_claim_definitive"]:
        unreadable = coverage["unreadable_pages"]
        partial = coverage["partial_pages"]
        issues.append(
            _issue(
                finding_id=finding.finding_id,
                rule_id=finding.rule_id,
                issue_type=IssueType.EXTRACTION_FAILURE,
                explanation=(
                    "Absence claim cannot be treated as definitive for the supplied "
                    f"document because extraction is incomplete. Unreadable pages: "
                    f"{unreadable}; partial pages: {partial}. This is distinct from "
                    "information known to be absent from the entire contractual "
                    "relationship."
                ),
                suggested_followup=(
                    "Qualify the finding as limited to extractable pages of the "
                    "supplied PDF. Further review is required."
                ),
                requires_human_review=True,
                key_parts=(finding.finding_id, "missing_incomplete_extraction"),
            )
        )
    return issues


def _record_citation_summary(
    findings: list[Finding], issues: list[ValidationIssue]
) -> None:
    try:
        from contract_analysis.observability import record_event
        from contract_analysis.observability.summaries import citation_summary

        record_event(
            "Citation Validation Summary",
            citation_summary(findings, issues),
            jsonl_event_type=(
                "citation_validation_failed" if issues else "trace_event"
            ),
            severity="WARNING" if issues else "INFO",
        )
    except Exception:
        return


def validate_review_citations(state: ReviewState) -> list[ValidationIssue]:
    """Validate ReviewState citations against original page text only."""
    issues: list[ValidationIssue] = []
    document = state.get("document")
    if document is None:
        issues.append(
            ValidationIssue(
                issue_id=stable_id("issue", "review_citation", "no_document"),
                issue_type=IssueType.EXTRACTION_FAILURE,
                explanation="Cannot validate citations without a loaded document.",
                suggested_followup="Re-run ingestion for the contract PDF.",
                requires_human_review=True,
            )
        )
        return issues

    seen: set[tuple[object, ...]] = set()
    for ev, finding_id, rule_id, finding in _iter_review_evidence(state):
        key = (
            finding_id,
            ev.page_number,
            ev.start_offset,
            ev.end_offset,
            ev.exact_quote,
            ev.section_id,
        )
        if key in seen:
            continue
        seen.add(key)
        issues.extend(
            _validate_review_evidence(
                ev,
                document=document,
                finding_id=finding_id,
                rule_id=rule_id,
                finding=finding,
            )
        )

    findings = [record.current for record in (state.get("findings") or {}).values()]
    for finding in findings:
        issues.extend(_validate_review_missing_finding(finding, document))

    issues.sort(key=lambda i: i.issue_id)
    _record_citation_summary(findings, issues)
    return issues


def validate_citations(state: ReviewState) -> list[ValidationIssue]:
    """Validate citations against original page text."""
    return validate_review_citations(state)


def persist_exact_citation_matches(state: ReviewState) -> list[Finding]:
    """Mark quotations that match original page text as citation_match=EXACT."""
    document = state.get("document")
    findings = [record.current for record in (state.get("findings") or {}).values()]
    if document is None:
        return findings
    pages = _page_index_from_document(document)
    updated: list[Finding] = []
    for finding in findings:
        changed = False

        def _mark(rows: list[Evidence]) -> list[Evidence]:
            nonlocal changed
            marked: list[Evidence] = []
            for evidence in rows:
                page = pages.get(evidence.page_number)
                if (
                    page is not None
                    and evidence.document_id == document.document_id
                    and _offsets_match_page(page, evidence)
                    and evidence.citation_match != CitationMatchStatus.EXACT
                ):
                    evidence = evidence.model_copy(
                        update={"citation_match": CitationMatchStatus.EXACT}
                    )
                    changed = True
                marked.append(evidence)
            return marked

        assessments = []
        for assessment in finding.criterion_assessments:
            assessments.append(
                assessment.model_copy(
                    update={"supporting_evidence": _mark(list(assessment.supporting_evidence))}
                )
            )
        calculations = []
        for record in finding.calculation_records:
            calculations.append(
                record.model_copy(
                    update={"supporting_evidence": _mark(list(record.supporting_evidence))}
                )
            )
        next_finding = finding.model_copy(
            update={
                "evidence": _mark(list(finding.evidence)),
                "related_evidence": _mark(list(finding.related_evidence)),
                "conflicting_evidence": _mark(list(finding.conflicting_evidence)),
                "criterion_assessments": assessments,
                "calculation_records": calculations,
            }
        )
        updated.append(next_finding if changed else finding)
    return updated
