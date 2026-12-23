"""Canonical report projections from validated review state.

Reporting consumes stored application and model fields. It does not
re-interpret contractual language or invent party names from narrative.
"""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.identity import dedupe_parties
from contract_analysis.core.models import (
    CitationMatchStatus,
    Finding,
    FindingStatus,
    HumanResolutionStatus,
    InterpretationStatus,
    IssueType,
    Severity,
    current_semantic_verification,
)
from contract_analysis.core.state import ReviewState

_MATERIAL_SEVERITIES = frozenset(
    {Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL}
)
_UNRESOLVED_VALIDATION_TYPES = frozenset(
    {
        IssueType.INVALID_CITATION,
        IssueType.MISSING_RULE_EVALUATION,
        IssueType.INVALID_APPLICABILITY,
        IssueType.INCOMPLETE_ANALYSIS,
        IssueType.UNSUPPORTED_CONCLUSION,
        IssueType.OVERLOOKED_EXCEPTION,
        IssueType.MISSING_CHUNK_COVERAGE,
        IssueType.EXTRACTION_FAILURE,
        IssueType.UNSUPPORTED_INPUT,
    }
)


def canonical_finding(
    finding: Finding,
    verification_results: Mapping[str, Any] | None = None,
) -> Finding:
    """Return a copy whose compatibility mirror matches the canonical verdict."""
    verdict = current_semantic_verification(finding, verification_results)
    if verdict == finding.verification_status:
        return finding
    return finding.model_copy(update={"verification_status": verdict})


def canonical_findings(state: ReviewState) -> list[Finding]:
    results = state.get("verification_results") or {}
    return [
        canonical_finding(record.current, results)
        for record in (state.get("findings") or {}).values()
    ]


def finding_citation_validity(
    finding: Finding,
    validation_issues: Mapping[str, Any] | None = None,
) -> CitationMatchStatus:
    """Read stored citation-match results. Do not re-match quotations."""
    for issue in (validation_issues or {}).values():
        if (
            getattr(issue, "finding_id", None) == finding.finding_id
            and getattr(issue, "issue_type", None) == IssueType.INVALID_CITATION
            and not str(getattr(issue, "explanation", "")).startswith("Resolved:")
        ):
            return CitationMatchStatus.NOT_FOUND
    matches = [
        evidence.citation_match
        for evidence in (
            *finding.evidence,
            *finding.related_evidence,
            *finding.conflicting_evidence,
        )
    ]
    if not matches:
        return CitationMatchStatus.UNCHECKED
    if any(match == CitationMatchStatus.NOT_FOUND for match in matches):
        return CitationMatchStatus.NOT_FOUND
    if all(match == CitationMatchStatus.EXACT for match in matches):
        return CitationMatchStatus.EXACT
    return CitationMatchStatus.UNCHECKED


def interpretation_is_resolved(finding: Finding) -> bool:
    return finding.interpretation_status == InterpretationStatus.RESOLVED or (
        finding.human_resolution
        in (HumanResolutionStatus.ACCEPTED, HumanResolutionStatus.PROVIDED)
    )


def finding_has_unresolved_interpretation(finding: Finding) -> bool:
    if interpretation_is_resolved(finding):
        return False
    if finding.interpretation_status == InterpretationStatus.UNRESOLVED:
        return True
    if finding.human_resolution in (
        HumanResolutionStatus.PENDING,
        HumanResolutionStatus.UNRESOLVED,
    ):
        return True
    return finding.status == FindingStatus.AMBIGUOUS


def finding_is_unresolved_material(finding: Finding) -> bool:
    if finding_has_unresolved_interpretation(finding):
        return True
    if finding.status == FindingStatus.UNVERIFIED:
        return True
    if finding.human_resolution == HumanResolutionStatus.UNRESOLVED:
        return True
    return False


def established_parties(state: Mapping[str, Any]) -> list[str]:
    """Collect stored finding party labels. Do not parse classification narrative."""
    collected: list[str] = []
    for record in (state.get("findings") or {}).values():
        current = getattr(record, "current", record)
        parties = getattr(current, "affected_parties", None)
        if parties is None and isinstance(current, dict):
            parties = current.get("affected_parties") or []
        for party in parties or []:
            text = str(party).strip()
            if text:
                collected.append(text)
    return dedupe_parties(collected)


def unresolved_validation_failures(state: ReviewState) -> bool:
    for issue in (state.get("validation_issues") or {}).values():
        if str(issue.explanation).startswith("Resolved:"):
            continue
        if issue.issue_type in _UNRESOLVED_VALIDATION_TYPES and not issue.requires_human_review:
            return True
    return False


def highest_severity(findings: list[Finding]) -> tuple[Severity, list[str]]:
    rank = {
        Severity.NONE: 0,
        Severity.LOW: 1,
        Severity.MEDIUM: 2,
        Severity.HIGH: 3,
        Severity.CRITICAL: 4,
    }
    level = Severity.NONE
    ids: list[str] = []
    for finding in findings:
        if rank[finding.severity] > rank[level]:
            level = finding.severity
            ids = [finding.finding_id]
        elif finding.severity == level and level != Severity.NONE:
            if finding.finding_id not in ids:
                ids.append(finding.finding_id)
    return level, ids


def material_or_any(findings: list[Finding]) -> list[Finding]:
    material = [finding for finding in findings if finding.severity in _MATERIAL_SEVERITIES]
    return material or findings
