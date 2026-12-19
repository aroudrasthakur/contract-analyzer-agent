"""Structured decision summaries for trace spans.

Summaries contain identifiers, enums, and counts derived from structured
outputs. They never contain chain-of-thought, prompts, or contract text.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Iterable, Mapping

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.core.models import (
    ContractReport,
    DecisionType,
    Document,
    ExecutionMetrics,
    Finding,
    FindingRecord,
    HumanDecision,
    HumanReviewItem,
    IssueType,
    RiskAggregation,
    ValidationIssue,
    VerificationResult,
)

_ID_LIST_LIMIT = 200


def _ids(values: Iterable[str]) -> list[str]:
    return sorted(dict.fromkeys(v for v in values if v))[:_ID_LIST_LIMIT]


def issues_summary(issues: Iterable[ValidationIssue]) -> dict[str, Any]:
    items = list(issues)
    by_type = Counter(i.issue_type.value for i in items)
    return {
        "issue_count": len(items),
        "issues_by_type": dict(sorted(by_type.items())),
        "issue_ids": _ids(i.issue_id for i in items),
        "related_rule_ids": _ids(i.rule_id for i in items if i.rule_id),
        "related_finding_ids": _ids(i.finding_id for i in items if i.finding_id),
        "related_chunk_ids": _ids(c for i in items for c in i.related_chunk_ids),
        "requires_human_review_count": sum(1 for i in items if i.requires_human_review),
    }


def plan_validation_failure_summary(issues: Iterable[ValidationIssue]) -> dict[str, Any]:
    """Richer metadata for Plan Validation Failed span events."""
    items = list(issues)
    summary = issues_summary(items)
    samples: dict[str, list[str]] = {}
    for issue_type, count in sorted(summary.get("issues_by_type", {}).items()):
        if count < 1:
            continue
        samples[issue_type] = [
            issue.explanation[:160]
            for issue in items
            if issue.issue_type.value == issue_type
        ][:5]
    summary["sample_explanations_by_type"] = samples
    chunk_ids = summary.get("related_chunk_ids") or []
    if chunk_ids:
        summary["related_chunk_id_sample"] = chunk_ids[:10]
        if len(chunk_ids) > 10:
            summary["related_chunk_id_omitted_count"] = len(chunk_ids) - 10
    return summary


def issues_by_type_with_ids(issues: Iterable[ValidationIssue], issue_type: IssueType) -> list[dict]:
    return [
        {"issue_id": i.issue_id, "finding_id": i.finding_id, "rule_id": i.rule_id}
        for i in issues
        if i.issue_type == issue_type
    ][:_ID_LIST_LIMIT]


def findings_summary(findings: list[Finding]) -> dict[str, Any]:
    return {
        "finding_count": len(findings),
        "finding_ids": _ids(f.finding_id for f in findings),
        "findings_by_status": dict(sorted(Counter(f.status.value for f in findings).items())),
        "findings_by_severity": dict(sorted(Counter(f.severity.value for f in findings).items())),
        "rule_ids_evaluated": _ids(f.rule_id for f in findings),
        "evidence_count": sum(len(f.evidence) for f in findings),
        "findings_without_evidence": _ids(f.finding_id for f in findings if not f.evidence),
        "criterion_assessment_count": sum(len(f.criterion_assessments) for f in findings),
        "calculation_count": sum(len(f.calculation_records) for f in findings),
    }


def revision_summary(records: Mapping[str, FindingRecord]) -> dict[str, Any]:
    revised = [fid for fid, rec in records.items() if rec.current_revision > 1]
    return {
        "finding_record_count": len(records),
        "revised_finding_count": len(revised),
        "revised_finding_ids": _ids(revised),
    }


def verification_summary(results: list[VerificationResult]) -> dict[str, Any]:
    verdicts = Counter(r.verdict.value for r in results)
    nested = [issue for r in results for issue in r.validation_issues]
    by_verdict: dict[str, list[str]] = {}
    for result in results:
        by_verdict.setdefault(result.verdict.value, []).append(result.finding_id)
    return {
        "findings_evaluated": len(results),
        "verdict_counts": dict(sorted(verdicts.items())),
        "finding_ids_by_verdict": {k: _ids(v) for k, v in sorted(by_verdict.items())},
        "overlooked_exceptions": issues_by_type_with_ids(nested, IssueType.OVERLOOKED_EXCEPTION),
        "contradictions": issues_by_type_with_ids(nested, IssueType.CONTRADICTION),
        "targeted_follow_up_count": sum(1 for i in nested if i.suggested_followup.strip()),
        "flagged_for_human_review": _ids(i.finding_id for i in nested if i.requires_human_review),
        "additional_evidence_count": sum(len(r.additional_evidence) for r in results),
    }


def metrics_summary(metrics: ExecutionMetrics, limits: ExecutionLimits) -> dict[str, Any]:
    """Observability counters only. Application execution quotas are not applied."""
    return {
        "llm_calls": metrics.llm_calls,
        "input_tokens": metrics.input_tokens,
        "output_tokens": metrics.output_tokens,
        "tool_calls": metrics.tool_calls,
        "active_seconds": round(metrics.active_seconds, 3),
        "provider_error": metrics.provider_error,
        "langgraph_recursion_limit": limits.langgraph_recursion_limit,
    }


def review_items_summary(items: Iterable[HumanReviewItem]) -> dict[str, Any]:
    entries = []
    for item in items:
        entries.append(
            {
                "review_id": item.review_id,
                "finding_ids": list(item.related_finding_ids),
                "rule_ids": list(item.related_rule_ids),
                "section_ids": list(item.related_sections),
                "ambiguity_category": item.issue_type.value,
                "competing_interpretation_count": len(item.alternative_interpretations),
                "investigations_performed_count": len(item.investigations_performed),
                "evidence_count": len(item.evidence),
            }
        )
    return {"review_item_count": len(entries), "review_items": entries[:_ID_LIST_LIMIT]}


def decisions_summary(
    decisions: Mapping[str, HumanDecision],
    items: Mapping[str, HumanReviewItem],
    *,
    content_mode: bool,
) -> dict[str, Any]:
    by_category = Counter(d.decision_type.value for d in decisions.values())
    unresolved = [
        rid
        for rid in items
        if rid not in decisions or decisions[rid].decision_type == DecisionType.LEAVE_UNRESOLVED
    ]
    summary: dict[str, Any] = {
        "decision_count": len(decisions),
        "decisions_by_category": dict(sorted(by_category.items())),
        "decision_category_by_review_id": {
            rid: d.decision_type.value for rid, d in sorted(decisions.items())
        },
        "remaining_unresolved_count": len(unresolved),
        "unresolved_review_ids": _ids(unresolved),
    }
    if content_mode:
        summary["decision_text_by_review_id"] = {
            rid: {
                "selected_interpretation": d.selected_interpretation,
                "justification": d.justification,
            }
            for rid, d in sorted(decisions.items())
        }
    return summary


def waiting_seconds(requested_at: str | None, resumed_at: datetime) -> float | None:
    if not requested_at:
        return None
    try:
        started = datetime.fromisoformat(requested_at)
    except ValueError:
        return None
    return round(max(0.0, (resumed_at - started).total_seconds()), 3)


def document_summary(document: Document) -> dict[str, Any]:
    statuses = Counter(page.extraction_status.value for page in document.pages)
    return {
        "document_id": document.document_id,
        "page_count": document.page_count,
        "pages_by_extraction_status": dict(sorted(statuses.items())),
        "extraction_warning_count": len(document.extraction_warnings),
        "extracted_character_count": sum(len(page.text) for page in document.pages),
    }


def coverage_summary(metrics: Any, issues: list[ValidationIssue]) -> dict[str, Any]:
    """Rule/clause coverage from ``validation.coverage.compute_coverage_metrics``.

    ``evaluated`` means a finding exists for the rule; ``verified`` additionally
    requires a SUPPORTED/PARTIALLY_SUPPORTED verification verdict.
    """
    return {
        "total_rules": metrics.total_general_rules,
        "applicable_rules": metrics.applicable_rules,
        "not_applicable_rules": metrics.not_applicable_rules,
        "evaluated_rules": metrics.evaluated_rules,
        "verified_rules": metrics.successfully_verified_rules,
        "missing_rule_evaluations": metrics.missing_evaluations,
        "unresolved_rules": metrics.unresolved_rules,
        "pct_applicable_evaluated": metrics.pct_applicable_evaluated,
        "pct_applicable_verified": metrics.pct_applicable_verified,
        "substantive_clauses": metrics.substantive_chunks,
        "substantive_clauses_reviewed": metrics.substantive_chunks_reviewed,
        "clause_coverage_pct": metrics.pct_substantive_chunks_reviewed,
        "missing_rule_evaluation_issues": issues_by_type_with_ids(
            issues, IssueType.MISSING_RULE_EVALUATION
        ),
        "issues": issues_summary(issues),
    }


def citation_summary(findings: list[Finding], issues: list[ValidationIssue]) -> dict[str, Any]:
    """Citation integrity only (quote/offset match); semantic support is verification's job."""
    total = sum(len(f.evidence) for f in findings)
    invalid = issues_by_type_with_ids(issues, IssueType.INVALID_CITATION)
    invalid_count = sum(1 for i in issues if i.issue_type == IssueType.INVALID_CITATION)
    return {
        "measures": "citation_integrity_not_semantic_support",
        "evidence_items_checked": total,
        "valid_citations": max(0, total - invalid_count),
        "invalid_citations": invalid_count,
        "invalid_citation_refs": invalid,
        "other_issues": issues_summary(
            i for i in issues if i.issue_type != IssueType.INVALID_CITATION
        ),
    }


def risk_summary(aggregation: RiskAggregation) -> dict[str, Any]:
    return {
        "overall_level": aggregation.overall_level.value,
        "counts_by_severity": dict(sorted(aggregation.counts_by_severity.items())),
        "counts_by_role": dict(sorted(aggregation.counts_by_role.items())),
        "top_finding_ids": list(aggregation.top_finding_ids),
    }


def report_summary(report: ContractReport) -> dict[str, Any]:
    return {
        "overall_analysis_status": report.overall_analysis_status.value,
        "classification": report.classification.primary_type.value,
        "verified_finding_count": len(report.verified_findings),
        "unresolved_finding_count": len(report.unresolved_findings),
        "human_decision_count": len(report.human_decisions),
        "rule_coverage_entry_count": len(report.rule_coverage),
        "extraction_warning_count": len(report.extraction_warnings),
        "provider_error": report.execution_metrics.provider_error,
    }
