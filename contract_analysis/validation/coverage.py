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
from contract_analysis.core.state import ReviewState
from contract_analysis.rules.registry import MANDATORY_RULE_IDS
from contract_analysis.validation.criterion_coverage import (
    criterion_coverage_complete,
    incomplete_criterion_ids,
    initialize_criterion_coverage,
    mandatory_rule_marked_inapplicable,
    missing_criterion_ids,
    unmatched_adverse_criteria,
    open_ended_incomplete,
)
from contract_analysis.validation.metrics import CoverageMetrics, _pct
from contract_analysis.validation.policy import PolicyOutcome, evaluate_company_policies


def _findings_by_rule(state: ReviewState) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = defaultdict(list)
    for fid, record in (state.get("findings") or {}).items():
        if record.current.retracted:
            continue
        rule_ids = [record.current.rule_id, *record.current.rule_ids]
        for rule_id in dict.fromkeys(rid for rid in rule_ids if rid):
            grouped[rule_id].append(fid)
    for key in grouped:
        grouped[key].sort()
    return grouped


def _verification_map(state: ReviewState) -> dict[str, Verdict]:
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


def compute_coverage_metrics(state: ReviewState) -> CoverageMetrics:
    return _compute_review_coverage_metrics(state)


def _compute_review_coverage_metrics(state: ReviewState) -> CoverageMetrics:
    review_rules = state.get("review_rules") or []
    assignments: dict[str, RuleAssignment] = state.get("rule_applicability") or {}
    findings_map = _findings_by_rule(state)
    finding_status = {
        fid: rec.current.status for fid, rec in (state.get("findings") or {}).items()
    }
    outcomes = state.get("rule_outcomes") or {}
    verdicts = {
        fid: rec.current.verification_status
        for fid, rec in (state.get("findings") or {}).items()
    }
    verdicts.update(_verification_map(state))

    entries: list[RuleCoverageEntry] = []
    incomplete_ids = set(incomplete_criterion_ids(state))
    applicable = 0
    not_applicable = 0
    evaluated = 0
    verified_count = 0
    missing_eval = 0
    unresolved = 0

    rule_ids = sorted({r.rule_id for r in review_rules})
    for rule_id in rule_ids:
        assignment = assignments.get(rule_id)
        finding_ids = list(findings_map.get(rule_id, []))
        outcome = outcomes.get(rule_id)
        if outcome is not None:
            for fid in outcome.finding_ids:
                if fid not in finding_ids:
                    finding_ids.append(fid)
            finding_ids.sort()
        if assignment is None:
            is_applicable = True
            applicable += 1
        elif assignment.applicable:
            is_applicable = True
            applicable += 1
        else:
            is_applicable = False
            not_applicable += 1

        has_finding = bool(finding_ids)
        has_outcome = outcome is not None
        criterion_coverage = state.get("criterion_coverage") or {}
        rule_entries = []
        rule_criteria_assessed = False
        if criterion_coverage:
            rule_entries = [
                entry for entry in criterion_coverage.values() if entry.rule_id == rule_id
            ]
            rule_criteria_assessed = bool(rule_entries) and all(
                entry.coverage_state.value in {"ASSESSED", "NOT_APPLICABLE"}
                and entry.criterion_id not in incomplete_ids
                for entry in rule_entries
            )
        is_evaluated = rule_criteria_assessed if rule_entries else (has_finding or has_outcome)
        needs_evaluation = (
            assignment is None
            or is_applicable
            or rule_id in MANDATORY_RULE_IDS
        )
        if is_evaluated:
            evaluated += 1
        elif needs_evaluation:
            missing_eval += 1

        is_verified = False
        if has_finding:
            is_verified = all(
                verdicts.get(fid) in (Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED)
                and finding_status.get(fid) != FindingStatus.UNVERIFIED
                for fid in finding_ids
            )
            if any(
                finding_status.get(fid) == FindingStatus.UNVERIFIED for fid in finding_ids
            ):
                unresolved += 1
        elif has_outcome and outcome is not None:
            is_verified = outcome.classification != FindingStatus.UNVERIFIED
        is_verified = is_verified and is_evaluated
        if needs_evaluation and is_verified:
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

    applicable_evaluated = sum(
        1
        for e in entries
        if e.evaluated
        and (
            assignments.get(e.rule_id) is None
            or (
                (a := assignments.get(e.rule_id)) is not None and a.applicable
            )
            or e.rule_id in MANDATORY_RULE_IDS
        )
    )
    return CoverageMetrics(
        total_general_rules=len(rule_ids),
        applicable_rules=applicable,
        not_applicable_rules=not_applicable,
        evaluated_rules=evaluated,
        successfully_verified_rules=verified_count,
        missing_evaluations=missing_eval,
        unresolved_rules=unresolved,
        pct_applicable_evaluated=_pct(applicable_evaluated, applicable),
        pct_applicable_verified=_pct(verified_count, applicable),
        substantive_chunks=0,
        substantive_chunks_reviewed=0,
        pct_substantive_chunks_reviewed=0.0,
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


def validate_rule_coverage(state: ReviewState) -> list[ValidationIssue]:
    return _validate_review_coverage(state)


def _validate_review_coverage(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    review_rules = state.get("review_rules") or []
    if not review_rules:
        issues.append(
            ValidationIssue(
                issue_id=stable_id("issue", "coverage", "no_rulebook"),
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation="No general review rules loaded; coverage cannot be validated.",
                suggested_followup="Load the general review rulebook before review.",
                requires_human_review=False,
            )
        )
        return issues

    metrics = compute_coverage_metrics(state)
    assignments: dict[str, RuleAssignment] = state.get("rule_applicability") or {}
    findings_by_rule = _findings_by_rule(state)
    outcomes = state.get("rule_outcomes") or {}
    rule_ids = sorted({r.rule_id for r in review_rules})
    criterion_coverage = state.get("criterion_coverage") or {}
    if criterion_coverage or state.get("criterion_assessments"):
        coverage = criterion_coverage or initialize_criterion_coverage()
        for criterion_id in missing_criterion_ids(coverage):
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "missing_criterion", criterion_id),
                    rule_id=coverage.get(criterion_id).rule_id if coverage.get(criterion_id) else None,
                    issue_type=IssueType.MISSING_RULE_EVALUATION,
                    explanation=f"Criterion {criterion_id} has not been assessed.",
                    suggested_followup=f"Assess criterion {criterion_id} with contract-based reasoning.",
                    requires_human_review=False,
                )
            )
        for criterion_id in unmatched_adverse_criteria(state):
            assessment = state["criterion_assessments"][criterion_id]
            issues.append(ValidationIssue(
                issue_id=stable_id("issue", "unmatched_adverse_criterion", criterion_id),
                rule_id=assessment.rule_id,
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation=f"Criterion {criterion_id} proposes {assessment.proposed_outcome.value} without a matching active finding.",
                suggested_followup=f"Provide an evidence-supported finding or correct criterion {criterion_id}.",
                requires_human_review=False,
            ))
        if open_ended_incomplete(state):
            issues.append(ValidationIssue(
                issue_id=stable_id("issue", "open_ended_incomplete"),
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation="Open-ended review has not been completed.",
                suggested_followup="Complete the independent review beyond the rulebook.",
                requires_human_review=False,
            ))
        for rule_id in mandatory_rule_marked_inapplicable(coverage):
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "mandatory_exclusion", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=f"Mandatory rule {rule_id} must not be marked not applicable.",
                    suggested_followup=f"Evaluate mandatory rule {rule_id}.",
                    requires_human_review=False,
                )
            )
        if criterion_coverage_complete(coverage) and not any(
            issue.issue_type == IssueType.MISSING_RULE_EVALUATION for issue in issues
        ):
            # Criterion coverage is the authoritative completeness check.
            pass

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
                        f"Record applicability for {rule_id} with contract-based reasoning."
                    ),
                    requires_human_review=False,
                )
            )
        elif not assignment.applicability_reason.strip():
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "invalid_applicability", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=f"Rule {rule_id} lacks a defensible applicability justification.",
                    suggested_followup=(
                        f"Update applicability_reason for {rule_id} citing contract evidence."
                    ),
                    requires_human_review=False,
                )
            )
        elif rule_id in MANDATORY_RULE_IDS and not assignment.applicable:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "mandatory_exclusion", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=f"Mandatory rule {rule_id} must not be marked not applicable.",
                    suggested_followup=f"Evaluate mandatory rule {rule_id}.",
                    requires_human_review=False,
                )
            )

        needs_finding = (
            (assignment.applicable if assignment is not None else False)
            or rule_id in MANDATORY_RULE_IDS
        )
        finding_ids = findings_by_rule.get(rule_id, [])
        outcome = outcomes.get(rule_id)
        criterion_assessed = False
        if criterion_coverage:
            rule_entries = [
                entry for entry in criterion_coverage.values() if entry.rule_id == rule_id
            ]
            criterion_assessed = bool(rule_entries) and all(
                entry.coverage_state.value in {"ASSESSED", "NOT_APPLICABLE", "UNVERIFIED"}
                for entry in rule_entries
            )
        if needs_finding and not finding_ids and outcome is None and not criterion_assessed:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "missing_finding", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.MISSING_RULE_EVALUATION,
                    explanation=(
                        f"Rule {rule_id} requires a finding or rule outcome but none was recorded."
                    ),
                    suggested_followup=f"Complete review of rule {rule_id}.",
                    requires_human_review=False,
                )
            )

    document = state.get("document")
    if document is not None:
        for page in document.pages:
            if page.extraction_status.value in {"PARTIAL", "UNREADABLE"}:
                issues.append(
                    ValidationIssue(
                        issue_id=stable_id(
                            "issue", "extraction_gap", str(page.page_number)
                        ),
                        issue_type=IssueType.EXTRACTION_FAILURE,
                        explanation=(
                            f"Page {page.page_number} extraction status is "
                            f"{page.extraction_status.value}."
                        ),
                        suggested_followup=(
                            "Treat absence claims on this page as unresolved until a "
                            "readable copy is available."
                        ),
                        requires_human_review=page.extraction_status.value == "UNREADABLE",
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
                            f"Evaluate policy {policy.name} using verified facts or findings."
                        ),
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
                    "Address missing rule evaluations before treating the review as complete."
                ),
                requires_human_review=False,
            )
        )

    issues.sort(key=lambda i: i.issue_id)
    return issues
