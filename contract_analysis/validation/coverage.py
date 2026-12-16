"""Deterministic rule and clause coverage validation."""

from __future__ import annotations

from collections import defaultdict

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    FindingStatus,
    IssueType,
    RuleAssignment,
    RuleCoverageEntry,
    ValidationIssue,
    Verdict,
)
from contract_analysis.core.state import AnalysisState
from contract_analysis.rules.registry import MANDATORY_RULE_IDS
from contract_analysis.validation.metrics import CoverageMetrics, _pct
from contract_analysis.validation.policy import PolicyOutcome, evaluate_company_policies


_SUBSTANTIVE_MIN_CHARS = 20


def _findings_by_rule(state: AnalysisState) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for fid, record in (state.get("findings") or {}).items():
        grouped[record.current.rule_id].append(fid)
    for key in grouped:
        grouped[key].sort()
    return grouped


def _verification_map(state: AnalysisState) -> dict[str, Verdict]:
    return {
        fid: vr.verdict
        for fid, vr in (state.get("verification_results") or {}).items()
    }


def _rule_status_summary(
    evaluated: bool,
    verified: bool,
    finding_ids: list[str],
    findings_status: dict[str, FindingStatus],
) -> str:
    if not evaluated:
        return "not_evaluated"
    if not finding_ids:
        return "evaluated_no_finding_ids"
    statuses = {findings_status.get(fid, FindingStatus.UNVERIFIED) for fid in finding_ids}
    if FindingStatus.UNVERIFIED in statuses:
        return "unverified"
    if verified:
        return "verified"
    if FindingStatus.MISSING in statuses:
        return "missing_provision"
    return "evaluated_unverified"


def compute_coverage_metrics(state: AnalysisState) -> CoverageMetrics:
    review_rules = state.get("review_rules") or []
    assignments: dict[str, RuleAssignment] = state.get("rule_assignments") or {}
    findings_map = _findings_by_rule(state)
    verdicts = _verification_map(state)
    finding_status = {
        fid: rec.current.status for fid, rec in (state.get("findings") or {}).items()
    }

    entries: list[RuleCoverageEntry] = []
    applicable = 0
    not_applicable = 0
    evaluated = 0
    verified_count = 0
    missing_eval = 0
    unresolved = 0

    rule_ids = sorted({r.rule_id for r in review_rules})
    for rule_id in rule_ids:
        assignment = assignments.get(rule_id)
        finding_ids = findings_map.get(rule_id, [])
        is_applicable = bool(assignment and assignment.applicable)
        if assignment is None:
            is_applicable = False
        elif assignment.applicable:
            applicable += 1
        else:
            not_applicable += 1

        has_finding = bool(finding_ids)
        is_evaluated = has_finding
        if is_evaluated:
            evaluated += 1
        else:
            missing_eval += 1

        is_verified = False
        if has_finding:
            is_verified = all(
                verdicts.get(fid) in (Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED)
                and finding_status.get(fid) != FindingStatus.UNVERIFIED
                for fid in finding_ids
            )
            if any(finding_status.get(fid) == FindingStatus.UNVERIFIED for fid in finding_ids):
                unresolved += 1
        if is_applicable and is_verified:
            verified_count += 1

        entries.append(
            RuleCoverageEntry(
                rule_id=rule_id,
                evaluated=is_evaluated,
                finding_ids=finding_ids,
                status_summary=_rule_status_summary(
                    is_evaluated, is_verified, finding_ids, finding_status
                ),
            )
        )

    chunks = state.get("clause_chunks") or []
    chunk_tags = state.get("chunk_tags") or {}
    reviewed_chunk_ids: set[str] = set()
    for rec in (state.get("findings") or {}).values():
        reviewed_chunk_ids.update(rec.current.related_chunk_ids)
    for tag in chunk_tags.values():
        if tag.rule_ids:
            reviewed_chunk_ids.add(tag.chunk_id)

    substantive = [c for c in chunks if len(c.text.strip()) >= _SUBSTANTIVE_MIN_CHARS]
    substantive_reviewed = sum(1 for c in substantive if c.chunk_id in reviewed_chunk_ids)

    return CoverageMetrics(
        total_general_rules=len(rule_ids),
        applicable_rules=applicable,
        not_applicable_rules=not_applicable,
        evaluated_rules=evaluated,
        successfully_verified_rules=verified_count,
        missing_evaluations=missing_eval,
        unresolved_rules=unresolved,
        pct_applicable_evaluated=_pct(
            sum(
                1
                for e in entries
                if e.evaluated
                and (a := assignments.get(e.rule_id)) is not None
                and a.applicable
            ),
            applicable,
        ),
        pct_applicable_verified=_pct(verified_count, applicable),
        substantive_chunks=len(substantive),
        substantive_chunks_reviewed=substantive_reviewed,
        pct_substantive_chunks_reviewed=_pct(substantive_reviewed, len(substantive)),
        rule_entries=tuple(sorted(entries, key=lambda e: e.rule_id)),
    )


def _metrics_explanation(metrics: CoverageMetrics) -> str:
    return (
        f"Coverage metrics: total_rules={metrics.total_general_rules}, "
        f"applicable={metrics.applicable_rules}, not_applicable={metrics.not_applicable_rules}, "
        f"evaluated={metrics.evaluated_rules}, verified={metrics.successfully_verified_rules}, "
        f"missing_evaluations={metrics.missing_evaluations}, unresolved={metrics.unresolved_rules}, "
        f"pct_applicable_evaluated={metrics.pct_applicable_evaluated}, "
        f"pct_applicable_verified={metrics.pct_applicable_verified}, "
        f"substantive_chunks={metrics.substantive_chunks}, "
        f"chunks_reviewed={metrics.substantive_chunks_reviewed}, "
        f"pct_chunks_reviewed={metrics.pct_substantive_chunks_reviewed}"
    )


def validate_rule_coverage(state: AnalysisState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    review_rules = state.get("review_rules") or []
    if not review_rules:
        issues.append(
            ValidationIssue(
                issue_id=stable_id("issue", "coverage", "no_rulebook"),
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation="No general review rules loaded; coverage cannot be validated.",
                suggested_followup="Load the general review rulebook before specialist analysis.",
                requires_human_review=False,
            )
        )
        return issues

    metrics = compute_coverage_metrics(state)
    assignments: dict[str, RuleAssignment] = state.get("rule_assignments") or {}
    findings_by_rule = _findings_by_rule(state)
    completed = set(state.get("completed_task_ids") or [])
    plan = state.get("plan")
    task_rule_map: dict[str, list[str]] = {}
    if plan:
        for task in plan.tasks:
            task_rule_map[task.task_id] = list(task.rule_ids)

    rule_ids = sorted({r.rule_id for r in review_rules})

    for rule_id in rule_ids:
        assignment = assignments.get(rule_id)
        if assignment is None:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "missing_assignment", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.MISSING_RULE_EVALUATION,
                    explanation=f"Rule {rule_id} has no applicability decision.",
                    suggested_followup=(
                        f"Record RuleAssignment for {rule_id} with applicability reasoning "
                        "and initial chunk references."
                    ),
                    requires_human_review=False,
                )
            )
            continue

        if not assignment.applicability_reason.strip():
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "invalid_applicability", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=f"Rule {rule_id} lacks a defensible applicability justification.",
                    suggested_followup=(
                        f"Update applicability_reason for {rule_id} citing contract evidence."
                    ),
                    requires_human_review=assignment.applicable,
                )
            )

        needs_finding = assignment.applicable or rule_id in MANDATORY_RULE_IDS
        finding_ids = findings_by_rule.get(rule_id, [])
        if needs_finding and not finding_ids:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "missing_finding", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.MISSING_RULE_EVALUATION,
                    explanation=(
                        f"Rule {rule_id} requires a finding but none was recorded."
                    ),
                    suggested_followup=(
                        f"Dispatch or complete specialist task covering rule {rule_id}."
                    ),
                    requires_human_review=False,
                )
            )

        for task_id, rule_list in task_rule_map.items():
            if rule_id not in rule_list:
                continue
            if not assignment.applicable:
                continue
            if task_id not in completed:
                issues.append(
                    ValidationIssue(
                        issue_id=stable_id("issue", "incomplete_task", rule_id, task_id),
                        rule_id=rule_id,
                        issue_type=IssueType.INCOMPLETE_ANALYSIS,
                        explanation=(
                            f"Task {task_id} for applicable rule {rule_id} is not completed."
                        ),
                        suggested_followup=f"Complete task {task_id} or record explicit failure.",
                        requires_human_review=False,
                    )
                )

    chunks = state.get("clause_chunks") or []
    chunk_tags = state.get("chunk_tags") or {}
    reviewed: set[str] = set()
    for rec in (state.get("findings") or {}).values():
        reviewed.update(rec.current.related_chunk_ids)
    for tag in chunk_tags.values():
        if tag.rule_ids:
            reviewed.add(tag.chunk_id)

    for chunk in chunks:
        if len(chunk.text.strip()) < _SUBSTANTIVE_MIN_CHARS:
            continue
        if chunk.chunk_id not in reviewed:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "missing_chunk", chunk.chunk_id),
                    rule_id=None,
                    issue_type=IssueType.MISSING_CHUNK_COVERAGE,
                    explanation=(
                        f"Substantive chunk {chunk.chunk_id} (section {chunk.section_id}) "
                        "has no analysis assignment."
                    ),
                    related_chunk_ids=[chunk.chunk_id],
                    suggested_followup=(
                        f"Tag chunk {chunk.chunk_id} with applicable rules or cite it in findings."
                    ),
                    requires_human_review=False,
                )
            )

    policies = state.get("company_policies") or []
    if policies:
        policy_outcomes = evaluate_company_policies(state)
        evaluated_policies = {o.policy_id for o in policy_outcomes}
        for policy in policies:
            if policy.policy_id not in evaluated_policies:
                issues.append(
                    ValidationIssue(
                        issue_id=stable_id("issue", "policy_missing", policy.policy_id),
                        rule_id=policy.policy_id,
                        issue_type=IssueType.INCOMPLETE_ANALYSIS,
                        explanation=(
                            f"Company policy {policy.policy_id} did not receive an evaluation."
                        ),
                        suggested_followup=(
                            f"Evaluate policy {policy.name} using verified facts or specialist findings."
                        ),
                        requires_human_review=False,
                    )
                )
            elif any(
                o.policy_id == policy.policy_id and o.outcome == PolicyOutcome.UNKNOWN
                for o in policy_outcomes
            ):
                issues.append(
                    ValidationIssue(
                        issue_id=stable_id("issue", "policy_unknown", policy.policy_id),
                        rule_id=policy.policy_id,
                        issue_type=IssueType.AMBIGUITY,
                        explanation=(
                            f"Company policy {policy.policy_id} outcome is UNKNOWN."
                        ),
                        suggested_followup=(
                            "Gather verified facts or verification for policy-related findings."
                        ),
                        requires_human_review=True,
                    )
                )

    all_finding_rules = set(findings_by_rule.keys())
    known_rules = set(rule_ids) | {p.policy_id for p in policies}
    orphan_rules = sorted(all_finding_rules - known_rules)
    for orphan in orphan_rules:
        for fid in findings_by_rule[orphan]:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "orphan_finding", orphan, fid),
                    finding_id=fid,
                    rule_id=orphan,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Finding {fid} references unknown rule/policy {orphan}; "
                        "result may disappear from coverage aggregates."
                    ),
                    suggested_followup="Map finding to a loaded review rule or company policy.",
                    requires_human_review=False,
                )
            )

    if metrics.missing_evaluations > 0:
        issues.append(
            ValidationIssue(
                issue_id=stable_id("issue", "coverage_summary"),
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation=_metrics_explanation(metrics),
                suggested_followup=(
                    "Address missing rule evaluations before treating verification as complete."
                ),
                requires_human_review=False,
            )
        )

    issues.sort(key=lambda i: i.issue_id)
    return issues