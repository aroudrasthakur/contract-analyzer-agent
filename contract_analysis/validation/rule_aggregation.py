"""Deterministic rule summaries from the current validated criterion state."""
from __future__ import annotations

from contract_analysis.core.models import (
    CoverageState, FindingStatus, RuleAssignment, RuleOutcome,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.rules.registry import MANDATORY_RULE_IDS
from contract_analysis.validation.criterion_coverage import (
    incomplete_criterion_ids, mandatory_rule_marked_inapplicable,
)

_OUTCOME_PRIORITY = (
    FindingStatus.RISK_IDENTIFIED, FindingStatus.MISSING, FindingStatus.AMBIGUOUS,
    FindingStatus.UNVERIFIED, FindingStatus.CLEAR, FindingStatus.NOT_APPLICABLE,
)


def aggregate_rule_results(state: ReviewState) -> dict:
    coverage = state.get("criterion_coverage") or {}
    assessments = state.get("criterion_assessments") or {}
    if not coverage or not assessments:
        return {}
    incomplete = set(incomplete_criterion_ids(state))
    mandatory_exclusions = set(mandatory_rule_marked_inapplicable(coverage))
    active = [record.current for record in (state.get("findings") or {}).values()
              if not record.current.retracted]
    assignments, outcomes = {}, {}
    for rule_id in sorted({entry.rule_id for entry in coverage.values()}):
        entries = [entry for entry in coverage.values() if entry.rule_id == rule_id]
        rows = [assessments[entry.criterion_id] for entry in entries if entry.criterion_id in assessments]
        gaps = [entry.criterion_id for entry in entries if entry.criterion_id in incomplete]
        all_excluded = all(entry.coverage_state == CoverageState.NOT_APPLICABLE for entry in entries)
        related = [finding for finding in active if rule_id in {finding.rule_id, *finding.rule_ids}]
        applicable = not all_excluded or rule_id in MANDATORY_RULE_IDS or any(f.status in {FindingStatus.RISK_IDENTIFIED, FindingStatus.MISSING, FindingStatus.AMBIGUOUS} for f in related)
        reason = next(
            (row.reasoning or row.explanation for row in rows if row.reasoning or row.explanation),
            "Criterion assessments are pending.",
        )
        if rule_id in mandatory_exclusions:
            reason = "Mandatory rule exclusion requires correction.\n" + reason
        assignments[rule_id] = RuleAssignment(
            rule_id=rule_id, applicable=applicable, applicability_reason=reason
        )
        statuses = {
            entry.proposed_outcome for entry in entries
            if entry.coverage_state in {CoverageState.ASSESSED, CoverageState.NOT_APPLICABLE}
        }
        statuses.update(finding.status for finding in related)
        if gaps or rule_id in mandatory_exclusions:
            statuses.add(FindingStatus.UNVERIFIED)
        # Explicit risk/ambiguity/missing findings remain visible even when some
        # associated criteria are not yet complete.
        classification = next((status for status in _OUTCOME_PRIORITY if status in statuses), FindingStatus.UNVERIFIED)
        notes = "Incomplete criteria: " + ", ".join(gaps) if gaps else ""
        if rule_id in mandatory_exclusions:
            notes = (notes + " Mandatory rule cannot be excluded.").strip()
        outcomes[rule_id] = RuleOutcome(
            rule_id=rule_id, classification=classification,
            finding_ids=sorted(finding.finding_id for finding in related), notes=notes,
        )
    return {"rule_applicability": assignments, "rule_outcomes": outcomes}
