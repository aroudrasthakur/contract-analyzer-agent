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
        if materialized.get("contracting_parties") is not None:
            updates["contracting_parties"] = list(materialized.get("contracting_parties") or [])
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
        if state.get("open_ended_review_status") != "ASSESSED" and materialized.get("open_ended_review_status"):
            updates["open_ended_review_status"] = materialized["open_ended_review_status"]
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


def restrict_targeted_review(state: ReviewState, materialized: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Reject unauthorized modifications before they reach LangGraph reducers."""
    decision = state.get("routing_decision")
    criteria = set(decision.targeted_criterion_ids if decision else [])
    finding_ids = set(decision.targeted_finding_ids if decision else [])
    existing = state.get("findings") or {}
    # Human clarification has an explicit scope derived from the answered item.
    ctx = state.get("observability_context") or {}
    if ctx.get("human_requires_reassessment"):
        # Earlier decisions are context, not permission to rewrite their findings.
        finding_ids.clear()
        criteria.clear()
        for rid in ctx.get("human_updated_review_ids") or []:
            item = (state.get("human_review_items") or {}).get(rid)
            if item:
                finding_ids.update(item.related_finding_ids)
                criteria.update(getattr(item, "related_criterion_ids", []))
    for fid in finding_ids:
        if fid in existing:
            criteria.update(existing[fid].current.related_criterion_ids)
    allowed_findings = finding_ids | {
        fid for fid, record in existing.items()
        if criteria.intersection(record.current.related_criterion_ids)
    }
    open_gap = state.get("open_ended_review_status") != "ASSESSED"
    result = dict(materialized)
    errors: list[str] = []
    result["criterion_assessments"] = []
    for assessment in materialized.get("criterion_assessments") or []:
        if assessment.criterion_id not in criteria:
            errors.append(f"Out-of-scope criterion correction rejected: {assessment.criterion_id}")
        else:
            result["criterion_assessments"].append(assessment)
    accepted = []
    remapped_ids: dict[str, str] = {}
    for finding in materialized.get("findings") or []:
        fid = finding.finding_id
        ref = finding.local_finding_reference
        matches = [key for key in allowed_findings if key in existing
                   and (ref == key or (ref and ref == existing[key].current.local_finding_reference))]
        if len(matches) == 1 and matches[0] != fid:
            remapped_ids[fid] = matches[0]
            fid = matches[0]
            finding = finding.model_copy(update={"finding_id": fid})
        # Deterministic arithmetic cannot be retracted or replaced by a model.
        if fid in existing and existing[fid].current.local_finding_reference == "deterministic-recurring-total":
            errors.append(f"Model attempted to modify deterministic calculation {fid}")
            continue
        related = bool(criteria.intersection(finding.related_criterion_ids))
        if fid in existing:
            allowed = fid in allowed_findings
        else:
            # New independent discoveries may be returned as requested open-ended
            # review, or when they cite the same span as a targeted finding.
            span = lambda ev: (ev.page_number, ev.start_offset, ev.end_offset)
            known_spans = {span(ev) for key in allowed_findings if key in existing
                           for ev in existing[key].current.evidence}
            allowed = related or (finding.finding_source.value in {"OPEN_ENDED", "BOTH"}
                                  and (open_gap or any(span(ev) in known_spans for ev in finding.evidence)))
        if allowed:
            accepted.append(finding)
        else:
            errors.append(f"Out-of-scope finding modification rejected: {fid}")
    result["findings"] = accepted
    result["retractions"] = [fid for fid in materialized.get("retractions") or []
                             if fid in allowed_findings and
                             not (fid in existing and existing[fid].current.local_finding_reference == "deterministic-recurring-total")]
    for fid in materialized.get("retractions") or []:
        if fid not in allowed_findings:
            errors.append(f"Out-of-scope finding retraction rejected: {fid}")
    accepted_ids = {finding.finding_id for finding in accepted}
    result["verification_results"] = [
        item.model_copy(update={"finding_id": remapped_ids.get(item.finding_id, item.finding_id)})
        for item in materialized.get("verification_results") or []
        if remapped_ids.get(item.finding_id, item.finding_id) in accepted_ids
    ]
    return result, errors
