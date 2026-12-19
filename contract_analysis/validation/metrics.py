"""Deterministic coverage and citation metrics (not an accuracy score)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from contract_analysis.core.models import (
    CitationMatchStatus,
    IssueType,
    RuleCoverageEntry,
    Verdict,
)

MANDATORY_RULE_IDS: frozenset[str] = frozenset(
    {
        "GEN-01",
        "GEN-02",
        "GEN-03",
        "CMP-01",
        "CMP-02",
        "CMP-03",
        "CMP-04",
        "CMP-05",
    }
)


@dataclass(frozen=True)
class CoverageMetrics:
    total_general_rules: int
    applicable_rules: int
    not_applicable_rules: int
    evaluated_rules: int
    successfully_verified_rules: int
    missing_evaluations: int
    unresolved_rules: int
    pct_applicable_evaluated: float
    pct_applicable_verified: float
    substantive_chunks: int
    substantive_chunks_reviewed: int
    pct_substantive_chunks_reviewed: float
    rule_entries: tuple[RuleCoverageEntry, ...]


@dataclass(frozen=True)
class CitationValidationMetrics:
    """Exact-quote checks against original page text. Independent of semantic support."""

    citations_checked: int
    exact_matches: int
    invalid_quotations: int
    incorrect_source_pages: int
    ambiguous_quotation_locations: int
    unavailable_source_text: int
    finding_ids: tuple[str, ...]
    duration_ms: float
    measures: str = "citation_integrity_not_semantic_support"

    def as_trace_outputs(self) -> dict[str, Any]:
        return {
            "measures": self.measures,
            "citations_checked": self.citations_checked,
            "exact_matches": self.exact_matches,
            "invalid_quotations": self.invalid_quotations,
            "incorrect_source_pages": self.incorrect_source_pages,
            "ambiguous_quotation_locations": self.ambiguous_quotation_locations,
            "unavailable_source_text": self.unavailable_source_text,
            "finding_ids": list(self.finding_ids),
            "duration_ms": self.duration_ms,
        }


@dataclass(frozen=True)
class ReviewCoverageMetrics:
    """Rule-coverage counts for the 27-rule book on the revised path."""

    total_rules: int
    mandatory_rules: int
    applicable_rules: int
    justified_exclusions: int
    reviewed_rules: int
    missing_rule_outcomes: int
    duration_ms: float
    missing_rule_ids: tuple[str, ...] = field(default_factory=tuple)

    def as_trace_outputs(self) -> dict[str, Any]:
        return {
            "total_rules": self.total_rules,
            "mandatory_rules": self.mandatory_rules,
            "applicable_rules": self.applicable_rules,
            "justified_exclusions": self.justified_exclusions,
            "reviewed_rules": self.reviewed_rules,
            "missing_rule_outcomes": self.missing_rule_outcomes,
            "missing_rule_ids": list(self.missing_rule_ids),
            "duration_ms": self.duration_ms,
        }


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return round(100.0 * numerator / denominator, 2)


def _get(state: Mapping[str, Any], key: str, default: Any = None) -> Any:
    value = state.get(key) if hasattr(state, "get") else None
    return default if value is None else value


def citation_validation_metrics(
    state: Mapping[str, Any],
    *,
    duration_ms: float = 0.0,
) -> CitationValidationMetrics:
    """Count citation outcomes from current findings and validation issues."""
    findings = [record.current for record in _get(state, "findings", {}).values()]
    finding_ids = tuple(sorted({f.finding_id for f in findings}))
    evidence_items = [ev for finding in findings for ev in finding.evidence]
    related = [ev for finding in findings for ev in getattr(finding, "related_evidence", [])]
    conflicting = [ev for finding in findings for ev in getattr(finding, "conflicting_evidence", [])]
    all_evidence = evidence_items + related + conflicting
    checked = len(all_evidence)
    exact = sum(1 for ev in all_evidence if ev.citation_match == CitationMatchStatus.EXACT)
    not_found = sum(1 for ev in all_evidence if ev.citation_match == CitationMatchStatus.NOT_FOUND)
    issues = list(_get(state, "validation_issues", {}).values())
    invalid_issues = [i for i in issues if i.issue_type == IssueType.INVALID_CITATION]
    incorrect_pages = 0
    ambiguous = 0
    unavailable = 0
    invalid_quotations = max(not_found, len(invalid_issues))
    document = _get(state, "document")
    pages = {page.page_number: page for page in getattr(document, "pages", [])} if document else {}
    for ev in all_evidence:
        page = pages.get(ev.page_number)
        if document is not None and page is None:
            incorrect_pages += 1
        elif page is not None and getattr(page.extraction_status, "value", page.extraction_status) == "UNREADABLE":
            unavailable += 1
        if ev.citation_match == CitationMatchStatus.NOT_FOUND and page is not None:
            occurrences = page.text.count(ev.exact_quote) if ev.exact_quote else 0
            if occurrences > 1:
                ambiguous += 1
    return CitationValidationMetrics(
        citations_checked=checked,
        exact_matches=exact,
        invalid_quotations=invalid_quotations,
        incorrect_source_pages=incorrect_pages,
        ambiguous_quotation_locations=ambiguous,
        unavailable_source_text=unavailable,
        finding_ids=finding_ids,
        duration_ms=duration_ms,
    )


def review_coverage_metrics(
    state: Mapping[str, Any],
    *,
    duration_ms: float = 0.0,
) -> ReviewCoverageMetrics:
    """Coverage of general rules using applicability and rule outcomes."""
    rules = list(_get(state, "review_rules", []))
    total = len(rules)
    rule_ids = {rule.rule_id for rule in rules}
    mandatory = len([rid for rid in rule_ids if rid in MANDATORY_RULE_IDS]) or len(MANDATORY_RULE_IDS)
    applicability = _get(state, "rule_applicability", None)
    if applicability is None:
        applicability = _get(state, "rule_assignments", {})
    applicable_ids = {
        rid for rid, assignment in applicability.items() if getattr(assignment, "applicable", False)
    }
    excluded_ids = {
        rid
        for rid, assignment in applicability.items()
        if not getattr(assignment, "applicable", True)
        and str(getattr(assignment, "applicability_reason", "") or "").strip()
    }
    outcomes = _get(state, "rule_outcomes", {})
    findings = [record.current for record in _get(state, "findings", {}).values()]
    reviewed_ids = set(outcomes) | {f.rule_id for f in findings} | {
        rid for f in findings for rid in getattr(f, "rule_ids", [])
    }
    expected = applicable_ids | (rule_ids & MANDATORY_RULE_IDS)
    missing = tuple(sorted(rid for rid in expected if rid not in reviewed_ids))
    return ReviewCoverageMetrics(
        total_rules=total,
        mandatory_rules=mandatory if rules else 0,
        applicable_rules=len(applicable_ids),
        justified_exclusions=len(excluded_ids),
        reviewed_rules=len(reviewed_ids & (expected or reviewed_ids)),
        missing_rule_outcomes=len(missing),
        duration_ms=duration_ms,
        missing_rule_ids=missing,
    )


def semantic_review_counts(state: Mapping[str, Any]) -> dict[str, int]:
    """Supported / partial / unsupported / ambiguous counts. Independent of citation match."""
    results = _get(state, "verification_results", {})
    findings = [record.current for record in _get(state, "findings", {}).values()]
    counts = {
        "supported": 0,
        "partially_supported": 0,
        "unsupported": 0,
        "ambiguous": 0,
        "not_reviewed": 0,
    }
    for finding in findings:
        result = results.get(finding.finding_id)
        verdict = result.verdict if result is not None else getattr(finding, "verification_status", None)
        if verdict == Verdict.SUPPORTED or getattr(verdict, "value", verdict) == "SUPPORTED":
            counts["supported"] += 1
        elif verdict == Verdict.PARTIALLY_SUPPORTED or getattr(verdict, "value", verdict) == "PARTIALLY_SUPPORTED":
            counts["partially_supported"] += 1
        elif verdict == Verdict.UNSUPPORTED or getattr(verdict, "value", verdict) == "UNSUPPORTED":
            counts["unsupported"] += 1
        elif verdict == Verdict.AMBIGUOUS or getattr(verdict, "value", verdict) == "AMBIGUOUS":
            counts["ambiguous"] += 1
        else:
            counts["not_reviewed"] += 1
    return counts
