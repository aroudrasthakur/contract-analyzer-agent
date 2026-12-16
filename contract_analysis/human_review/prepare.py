"""Build deterministic human review packages from analysis state."""

from __future__ import annotations

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    FindingStatus,
    IssueType,
    HumanReviewItem,
    Severity,
    ValidationIssue,
    Verdict,
)
from contract_analysis.core.state import AnalysisState

_MATERIAL_SEVERITIES = frozenset(
    {Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL}
)


def _collect_evidence(state: AnalysisState, finding_ids: list[str]):
    from contract_analysis.core.models import Evidence

    evidence: list[Evidence] = []
    seen: set[tuple[str, int, int, int]] = set()
    for fid in finding_ids:
        record = (state.get("findings") or {}).get(fid)
        if not record:
            continue
        for ev in record.current.evidence:
            key = (ev.chunk_id, ev.page_number, ev.start_offset, ev.end_offset)
            if key not in seen:
                seen.add(key)
                evidence.append(ev)
    return evidence


def _sections_from_evidence(state: AnalysisState, finding_ids: list[str]) -> list[str]:
    sections: set[str] = set()
    for fid in finding_ids:
        record = (state.get("findings") or {}).get(fid)
        if not record:
            continue
        for ev in record.current.evidence:
            sections.add(ev.section_id)
        sections.update(record.current.related_chunk_ids)
    return sorted(sections)


def _finding_context(state: AnalysisState, finding_ids: list[str]) -> tuple[list[str], list[str]]:
    alts: list[str] = []
    investigations: list[str] = []
    for fid in finding_ids:
        record = (state.get("findings") or {}).get(fid)
        if not record:
            continue
        alts.extend(record.current.alternative_interpretations)
        investigations.extend(record.current.missing_information)
    return list(dict.fromkeys(alts)), list(dict.fromkeys(investigations))


def _trigger_from_validation(issue: ValidationIssue, state: AnalysisState) -> HumanReviewItem | None:
    if not issue.requires_human_review:
        return None
    finding_ids = [issue.finding_id] if issue.finding_id else []
    rule_ids = [issue.rule_id] if issue.rule_id else []
    alts, investigations = _finding_context(state, finding_ids)
    if issue.suggested_followup:
        investigations = list(dict.fromkeys(investigations + [issue.suggested_followup]))
    review_id = stable_id(
        "review",
        issue.issue_type.value,
        ",".join(sorted(finding_ids)),
        ",".join(sorted(rule_ids)),
        issue.issue_id,
    )
    return HumanReviewItem(
        review_id=review_id,
        related_finding_ids=finding_ids,
        related_rule_ids=rule_ids,
        issue_type=issue.issue_type,
        title=f"Validation follow-up: {issue.issue_type.value}",
        explanation=issue.explanation,
        evidence=_collect_evidence(state, finding_ids),
        related_sections=_sections_from_evidence(state, finding_ids),
        investigations_performed=investigations,
        alternative_interpretations=alts,
        implications="Unresolved validation issue may affect material conclusions.",
        recommended_action=issue.suggested_followup,
    )


def _trigger_from_finding(state: AnalysisState) -> list[HumanReviewItem]:
    items: list[HumanReviewItem] = []
    verification = state.get("verification_results") or {}
    for fid, record in (state.get("findings") or {}).items():
        finding = record.current
        needs = False
        title = ""
        if finding.status == FindingStatus.AMBIGUOUS:
            needs = True
            title = f"Ambiguous finding: {finding.title}"
        elif finding.severity in _MATERIAL_SEVERITIES:
            vr = verification.get(fid)
            if vr and vr.verdict in (Verdict.UNSUPPORTED, Verdict.AMBIGUOUS):
                needs = True
                title = f"Unresolved verification: {finding.title}"
        if not needs:
            continue
        review_id = stable_id("review", "finding", fid, finding.status.value)
        items.append(
            HumanReviewItem(
                review_id=review_id,
                related_finding_ids=[fid],
                related_rule_ids=[finding.rule_id],
                issue_type=IssueType.AMBIGUITY
                if finding.status == FindingStatus.AMBIGUOUS
                else IssueType.UNSUPPORTED_CONCLUSION,
                title=title,
                explanation=finding.reasoning,
                evidence=list(finding.evidence),
                related_sections=_sections_from_evidence(state, [fid]),
                investigations_performed=list(finding.missing_information),
                alternative_interpretations=list(finding.alternative_interpretations),
                implications=finding.observation,
                recommended_action=finding.recommended_action or "Request contractual clarification.",
            )
        )
    return items


def _merge_key(item: HumanReviewItem) -> tuple[tuple[str, ...]]:
    return (tuple(sorted(item.related_finding_ids)),)


def prepare_review_items(state: AnalysisState) -> list[HumanReviewItem]:
    """Deterministic, idempotent human review package construction."""
    candidates: list[HumanReviewItem] = []

    for issue in (state.get("validation_issues") or {}).values():
        item = _trigger_from_validation(issue, state)
        if item:
            candidates.append(item)

    candidates.extend(_trigger_from_finding(state))

    merged: dict[tuple[tuple[str, ...]], HumanReviewItem] = {}
    for item in candidates:
        key = _merge_key(item)
        existing = merged.get(key)
        if existing is None:
            merged[key] = item
            continue
        alts = list(
            dict.fromkeys(
                existing.alternative_interpretations + item.alternative_interpretations
            )
        )
        investigations = list(
            dict.fromkeys(
                existing.investigations_performed + item.investigations_performed
            )
        )
        evidence = list(existing.evidence)
        seen = {
            (e.chunk_id, e.page_number, e.start_offset, e.end_offset) for e in evidence
        }
        for ev in item.evidence:
            key_ev = (ev.chunk_id, ev.page_number, ev.start_offset, ev.end_offset)
            if key_ev not in seen:
                seen.add(key_ev)
                evidence.append(ev)
        merged[key] = existing.model_copy(
            update={
                "alternative_interpretations": alts,
                "investigations_performed": investigations,
                "evidence": evidence,
                "related_rule_ids": sorted(
                    set(existing.related_rule_ids) | set(item.related_rule_ids)
                ),
            }
        )

    return sorted(merged.values(), key=lambda i: i.review_id)