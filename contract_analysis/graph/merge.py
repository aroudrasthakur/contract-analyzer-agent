"""Apply initial, targeted, and investigation results onto review state."""

from __future__ import annotations

from typing import Any

from contract_analysis.core.models import (
    CriterionAssessment,
    Finding,
    VerifiedEvidence,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.validation.criterion_coverage import apply_assessments, initialize_criterion_coverage


def _assessment_map(items: list[CriterionAssessment] | dict[str, CriterionAssessment]) -> dict[str, CriterionAssessment]:
    if isinstance(items, dict):
        return dict(items)
    return {item.criterion_id: item for item in items}


def apply_retractions(findings: list[Finding], retraction_ids: list[str]) -> list[Finding]:
    retracted = set(retraction_ids)
    updated: list[Finding] = []
    for finding in findings:
        if finding.finding_id in retracted:
            updated.append(finding.model_copy(update={"retracted": True}))
        else:
            updated.append(finding)
    return updated


def merge_materialized_review(
    state: ReviewState,
    materialized: dict[str, Any],
    *,
    initial: bool,
) -> dict[str, Any]:
    """Return state updates. Targeted results replace only affected records."""
    updates: dict[str, Any] = {}
    assessments = list(materialized.get("criterion_assessments") or [])
    if assessments:
        updates["criterion_assessments"] = _assessment_map(assessments)
        coverage = dict(state.get("criterion_coverage") or initialize_criterion_coverage())
        failed = {
            item.criterion_id
            for item in assessments
            if item.coverage_state.value == "VALIDATION_FAILED"
        }
        updates["criterion_coverage"] = apply_assessments(coverage, assessments, failed_ids=failed)

    evidence = materialized.get("verified_evidence") or {}
    if evidence:
        updates["verified_evidence"] = dict(evidence)

    findings = list(materialized.get("findings") or [])
    retractions = list(materialized.get("retractions") or [])
    if retractions:
        existing = [
            record.current
            for record in (state.get("findings") or {}).values()
            if record.current.finding_id in retractions
        ]
        findings = [*findings, *apply_retractions(existing, retractions)]
    if findings:
        updates["findings"] = findings

    if initial:
        if materialized.get("classification") is not None:
            updates["classification"] = materialized["classification"]
        if materialized.get("rule_applicability"):
            updates["rule_applicability"] = {
                item.rule_id: item for item in materialized["rule_applicability"]
            }
        if materialized.get("rule_outcomes"):
            updates["rule_outcomes"] = {
                item.rule_id: item for item in materialized["rule_outcomes"]
            }
        if materialized.get("extracted_facts") is not None:
            updates["extracted_facts"] = list(materialized.get("extracted_facts") or [])
        if materialized.get("open_ended_review_status"):
            updates["open_ended_review_status"] = materialized["open_ended_review_status"]
        updates["investigation_requests"] = list(materialized.get("investigation_requests") or [])
    else:
        if materialized.get("investigation_requests") is not None:
            updates["investigation_requests"] = list(materialized.get("investigation_requests") or [])
        elif materialized.get("remaining_uncertainty") or materialized.get("missing_external_information"):
            updates["investigation_requests"] = []
        else:
            updates["investigation_requests"] = []

    if materialized.get("verification_results"):
        updates["verification_results"] = {
            item.finding_id: item for item in materialized["verification_results"]
        }
    return updates


def evidence_by_id(state: ReviewState) -> dict[str, VerifiedEvidence]:
    return dict(state.get("verified_evidence") or {})
