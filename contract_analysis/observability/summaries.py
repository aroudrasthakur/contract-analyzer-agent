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
    AnalysisPlan,
    AnalysisTask,
    ClauseChunk,
    ContractReport,
    DecisionType,
    Document,
    ExecutionBudget,
    Finding,
    FindingRecord,
    HumanDecision,
    HumanReviewItem,
    IssueType,
    ReviewRule,
    RiskAggregation,
    ValidationIssue,
    VerificationResult,
)

_ID_LIST_LIMIT = 200


def _ids(values: Iterable[str]) -> list[str]:
    return sorted(dict.fromkeys(v for v in values if v))[:_ID_LIST_LIMIT]


def classification_summary(plan: AnalysisPlan) -> dict[str, Any]:
    c = plan.classification
    return {
        "primary_type": c.primary_type.value,
        "secondary_types": [t.value for t in c.secondary_types],
        "confidence": c.confidence.value,
        "classification_evidence_count": len(c.evidence),
    }


def rule_applicability_summary(plan: AnalysisPlan, rules: list[ReviewRule]) -> dict[str, Any]:
    assigned = {a.rule_id: a for a in plan.rule_assignments}
    applicable = _ids(rid for rid, a in assigned.items() if a.applicable)
    excluded = _ids(rid for rid, a in assigned.items() if not a.applicable)
    unassessed = _ids(r.rule_id for r in rules if r.rule_id not in assigned)
    return {
        "applicable_rule_ids": applicable,
        "excluded_rule_ids": excluded,
        "unassessed_rule_ids": unassessed,
        "applicable_rule_count": len(applicable),
        "excluded_rule_count": len(excluded),
        "unassessed_rule_count": len(unassessed),
    }


def clause_tagging_summary(plan: AnalysisPlan, chunks: list[ClauseChunk]) -> dict[str, Any]:
    tagged = {t.chunk_id for t in plan.chunk_tags if t.rule_ids or t.agent_roles}
    role_counts: Counter[str] = Counter()
    for tag in plan.chunk_tags:
        role_counts.update(r.value for r in tag.agent_roles)
    unassigned = [c.chunk_id for c in chunks if c.chunk_id not in tagged]
    return {
        "chunk_count": len(chunks),
        "tag_count": len(plan.chunk_tags),
        "tagged_clause_count": len(tagged),
        "unassigned_clause_count": len(unassigned),
        "unassigned_chunk_ids": _ids(unassigned),
        "tags_by_agent_role": dict(sorted(role_counts.items())),
    }


def task_generation_summary(tasks: list[AnalysisTask]) -> dict[str, Any]:
    role_counts = Counter(t.agent_role.value for t in tasks)
    return {
        "task_count": len(tasks),
        "task_ids": [t.task_id for t in tasks],
        "specialist_assignments": {t.task_id: t.agent_role.value for t in tasks},
        "tasks_by_agent_role": dict(sorted(role_counts.items())),
        "rule_ids_by_task": {t.task_id: list(t.rule_ids) for t in tasks},
        "initial_chunk_count_by_task": {t.task_id: len(t.initial_chunk_ids) for t in tasks},
        "tasks_with_prior_findings": [t.task_id for t in tasks if t.previous_finding_ids],
    }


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


def budget_summary(budget: ExecutionBudget, limits: ExecutionLimits) -> dict[str, Any]:
    used_tokens = budget.input_tokens + budget.output_tokens + budget.reserved_tokens
    return {
        "planning_rounds": budget.planning_rounds,
        "replanning_rounds": budget.replanning_rounds,
        "verification_rounds": budget.verification_rounds,
        "llm_calls": budget.llm_calls,
        "input_tokens": budget.input_tokens,
        "output_tokens": budget.output_tokens,
        "reserved_tokens": budget.reserved_tokens,
        "total_retrieval_calls": budget.total_retrieval_calls,
        "retrieval_calls_by_task": dict(budget.retrieval_calls_by_task),
        "active_processing_seconds": round(budget.active_processing_seconds, 3),
        "consecutive_no_progress_rounds": budget.consecutive_no_progress_rounds,
        "termination_reason": budget.termination_reason,
        "remaining": {
            "planning_rounds": max(0, limits.initial_planning_rounds - budget.planning_rounds),
            "replanning_rounds": max(0, limits.max_replanning_rounds - budget.replanning_rounds),
            "verification_rounds": max(
                0, limits.max_verification_rounds - budget.verification_rounds
            ),
            "llm_calls": max(0, limits.max_llm_calls - budget.llm_calls),
            "tokens": max(0, limits.max_total_tokens - used_tokens),
            "retrieval_calls": max(
                0, limits.max_total_retrieval_calls - budget.total_retrieval_calls
            ),
            "active_seconds": round(
                max(0.0, limits.max_active_processing_seconds - budget.active_processing_seconds),
                3,
            ),
        },
        "limits": {
            "max_llm_calls": limits.max_llm_calls,
            "max_total_tokens": limits.max_total_tokens,
            "max_total_retrieval_calls": limits.max_total_retrieval_calls,
            "max_retrieval_calls_per_task": limits.max_retrieval_calls_per_task,
            "max_concurrent_llm_requests": limits.max_concurrent_llm_requests,
            "max_active_processing_seconds": limits.max_active_processing_seconds,
            "max_consecutive_no_progress_rounds": limits.max_consecutive_no_progress_rounds,
        },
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


def chunking_summary(chunks: list[ClauseChunk]) -> dict[str, Any]:
    return {
        "chunk_count": len(chunks),
        "section_count": len({c.section_id for c in chunks}),
        "multi_page_chunk_count": sum(1 for c in chunks if len(c.page_numbers) > 1),
        "cross_reference_count": sum(len(c.cross_references) for c in chunks),
        "chunks_with_parent_section": sum(1 for c in chunks if c.parent_section_id),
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
        "termination_reason": report.execution_metrics.termination_reason,
    }
