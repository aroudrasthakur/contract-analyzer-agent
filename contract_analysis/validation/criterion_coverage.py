"""Criterion-level coverage tracking independent of the LLM."""

from __future__ import annotations

from contract_analysis.core.models import (
    Applicability,
    AssessmentStatus,
    CoverageState,
    CriterionAssessment,
    CriterionCoverageEntry,
    FindingStatus,
)
from contract_analysis.rules.loader import load_operational_rules
from contract_analysis.rules.registry import MANDATORY_RULE_IDS


def initialize_criterion_coverage() -> dict[str, CriterionCoverageEntry]:
    entries: dict[str, CriterionCoverageEntry] = {}
    for rule in load_operational_rules():
        for criterion in rule.review_criteria:
            entries[criterion.criterion_id] = CriterionCoverageEntry(
                rule_id=rule.rule_id,
                criterion_id=criterion.criterion_id,
            )
    return entries


def coverage_state_for(assessment: CriterionAssessment) -> CoverageState:
    if assessment.assessment_status == AssessmentStatus.NOT_EXAMINED:
        return CoverageState.NOT_EXAMINED
    if assessment.proposed_outcome == FindingStatus.UNVERIFIED or assessment.applicability == Applicability.UNKNOWN:
        return CoverageState.UNVERIFIED
    if (
        assessment.applicability == Applicability.NOT_APPLICABLE
        or assessment.proposed_outcome == FindingStatus.NOT_APPLICABLE
    ):
        return CoverageState.NOT_APPLICABLE
    if assessment.assessment_status == AssessmentStatus.ASSESSED:
        return CoverageState.ASSESSED
    return CoverageState.ASSESSMENT_RECEIVED


def apply_assessments(
    coverage: dict[str, CriterionCoverageEntry],
    assessments: list[CriterionAssessment] | dict[str, CriterionAssessment],
    *,
    failed_ids: set[str] | None = None,
) -> dict[str, CriterionCoverageEntry]:
    updated = dict(coverage or initialize_criterion_coverage())
    items = assessments.values() if isinstance(assessments, dict) else assessments
    failed = failed_ids or set()
    for assessment in items:
        criterion_id = assessment.criterion_id
        if criterion_id not in updated:
            continue
        state = CoverageState.VALIDATION_FAILED if criterion_id in failed else coverage_state_for(assessment)
        updated[criterion_id] = CriterionCoverageEntry(
            rule_id=assessment.rule_id,
            criterion_id=criterion_id,
            coverage_state=state,
            proposed_outcome=assessment.proposed_outcome,
            applicability=assessment.applicability,
            assessment_status=assessment.assessment_status,
        )
    return updated


def missing_criterion_ids(coverage: dict[str, CriterionCoverageEntry]) -> list[str]:
    expected = initialize_criterion_coverage()
    missing: list[str] = []
    for criterion_id in expected:
        entry = coverage.get(criterion_id)
        if entry is None or entry.coverage_state in {
            CoverageState.NOT_EXAMINED,
            CoverageState.ASSESSMENT_RECEIVED,
            CoverageState.VALIDATION_FAILED,
            CoverageState.UNVERIFIED,
        }:
            missing.append(criterion_id)
    return missing


def mandatory_rule_marked_inapplicable(
    coverage: dict[str, CriterionCoverageEntry],
) -> list[str]:
    blocked: list[str] = []
    by_rule: dict[str, list[CriterionCoverageEntry]] = {}
    for entry in coverage.values():
        by_rule.setdefault(entry.rule_id, []).append(entry)
    for rule_id in MANDATORY_RULE_IDS:
        entries = by_rule.get(rule_id) or []
        if entries and all(
            item.coverage_state == CoverageState.NOT_APPLICABLE
            or item.applicability == Applicability.NOT_APPLICABLE
            for item in entries
        ):
            blocked.append(rule_id)
    return blocked


def criterion_coverage_complete(coverage: dict[str, CriterionCoverageEntry]) -> bool:
    return not missing_criterion_ids(coverage) and not mandatory_rule_marked_inapplicable(coverage)


def unmatched_adverse_criteria(state) -> list[str]:
    """Adverse assessments must be represented by active, compatible findings."""
    findings = [record.current for record in (state.get("findings") or {}).values()
                if not record.current.retracted]
    adverse = {FindingStatus.RISK_IDENTIFIED, FindingStatus.AMBIGUOUS, FindingStatus.MISSING}
    return sorted(
        cid for cid, assessment in (state.get("criterion_assessments") or {}).items()
        if assessment.proposed_outcome in adverse
        and not any(cid in finding.related_criterion_ids
                    and finding.status == assessment.proposed_outcome
                    for finding in findings)
    )


def incomplete_criterion_ids(state) -> list[str]:
    coverage = state.get("criterion_coverage") or {}
    if not coverage:
        return []
    return sorted(set(missing_criterion_ids(coverage)) | set(unmatched_adverse_criteria(state)))


def open_ended_incomplete(state) -> bool:
    return bool(state.get("criterion_coverage")) and state.get("open_ended_review_status") != "ASSESSED"
