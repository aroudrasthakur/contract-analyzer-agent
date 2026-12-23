"""Deterministic risk aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from contract_analysis.core.models import (
    Finding,
    FindingStatus,
    RiskAggregation,
    Severity,
    SpecialistRole,
    Verdict,
    current_semantic_verification,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.reporting.canonical import (
    finding_is_unresolved_material,
    highest_severity,
    material_or_any,
)
from contract_analysis.reporting.sorting import category_for_rule, sort_findings
from contract_analysis.rules.registry import RULE_PREFIX_TO_ROLE
from contract_analysis.validation.policy import PolicyOutcome, evaluate_company_policies


@dataclass
class RiskBucket:
    role: SpecialistRole
    findings: list[Finding] = field(default_factory=list)
    verified_finding_ids: list[str] = field(default_factory=list)
    unverified_finding_ids: list[str] = field(default_factory=list)


@dataclass
class DetailedRiskAggregation:
    buckets: dict[SpecialistRole, RiskBucket]
    policy_failures: list[str]
    deduped_concerns: list[str]
    aggregation: RiskAggregation
    supported_risk_ids: list[str] = field(default_factory=list)
    partially_supported_risk_ids: list[str] = field(default_factory=list)
    unsupported_claim_ids: list[str] = field(default_factory=list)
    unresolved_ambiguity_ids: list[str] = field(default_factory=list)
    missing_information_ids: list[str] = field(default_factory=list)
    overall_level_finding_ids: list[str] = field(default_factory=list)
    highest_unresolved_severity: Severity = Severity.NONE
    unresolved_severity_finding_ids: list[str] = field(default_factory=list)
    groups: dict[str, dict[str, list[str]]] = field(default_factory=dict)


_SEVERITY_RANK = {
    Severity.NONE: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def _observe_aggregation(aggregation: RiskAggregation) -> None:
    try:
        from contract_analysis.observability import record_event
        from contract_analysis.observability.summaries import risk_summary
    except Exception:
        return
    try:
        summary = risk_summary(aggregation)
        record_event("Risk Summary", summary)
    except Exception:
        return


def _role_for_finding(finding: Finding) -> SpecialistRole:
    if finding.agent_role is not None:
        return finding.agent_role
    prefix = finding.rule_id.split("-", 1)[0].upper() if finding.rule_id else ""
    return RULE_PREFIX_TO_ROLE.get(prefix, SpecialistRole.COMPLETENESS)


def _verdict_for(state: Mapping[str, Any], finding: Finding) -> Verdict | None:
    return current_semantic_verification(
        finding, state.get("verification_results") or {}
    )


def _is_verified_risk(
    finding: Finding,
    verdicts: dict[str, Verdict],
) -> bool:
    if finding.status != FindingStatus.RISK_IDENTIFIED:
        return False
    verdict = verdicts.get(finding.finding_id)
    if verdict not in (Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED):
        return False
    return finding.status != FindingStatus.UNVERIFIED


def _dedupe_key(finding: Finding) -> tuple[str, str]:
    return (finding.rule_id, finding.title.strip().lower())


def _review_dedupe_key(finding: Finding) -> tuple[object, ...]:
    evidence_keys = tuple(
        sorted(
            (ev.page_number, ev.start_offset, ev.end_offset, ev.exact_quote)
            for ev in finding.evidence
        )
    )
    return (
        finding.status.value,
        finding.title.strip().lower(),
        evidence_keys,
    )


def aggregate_risks(state: ReviewState) -> RiskAggregation:
    detailed = aggregate_risks_detailed(state)
    return detailed.aggregation


def aggregate_risks_detailed(state: ReviewState) -> DetailedRiskAggregation:
    detailed = _aggregate_review_risks(state)
    _observe_aggregation(detailed.aggregation)
    return detailed


def _aggregate_review_risks(state: ReviewState) -> DetailedRiskAggregation:
    findings = [rec.current for rec in (state.get("findings") or {}).values()]
    buckets: dict[SpecialistRole, RiskBucket] = {
        role: RiskBucket(role=role) for role in SpecialistRole
    }

    supported: list[Finding] = []
    partial: list[Finding] = []
    unsupported: list[Finding] = []
    ambiguities: list[Finding] = []
    missing: list[Finding] = []

    groups: dict[str, dict[str, list[str]]] = {
        "category": {},
        "classification": {},
        "severity": {},
        "verification": {},
        "party": {},
        "human_resolution": {},
    }

    def _add(group: str, key: str, finding_id: str) -> None:
        groups[group].setdefault(key, [])
        if finding_id not in groups[group][key]:
            groups[group][key].append(finding_id)

    seen: dict[tuple[object, ...], Finding] = {}
    related_rules: dict[tuple[object, ...], set[str]] = {}
    for finding in sort_findings(findings):
        verdict = _verdict_for(state, finding)
        _add("category", category_for_rule(finding.rule_id), finding.finding_id)
        _add("classification", finding.status.value, finding.finding_id)
        _add("severity", finding.severity.value, finding.finding_id)
        _add(
            "verification",
            verdict.value if verdict is not None else "NOT_REVIEWED",
            finding.finding_id,
        )
        parties = finding.affected_parties or ["unspecified"]
        for party in parties:
            _add("party", party, finding.finding_id)
        _add("human_resolution", finding.human_resolution.value, finding.finding_id)

        role = _role_for_finding(finding)
        buckets[role].findings.append(finding)

        if finding_is_unresolved_material(finding):
            ambiguities.append(finding)
        if finding.status == FindingStatus.MISSING or finding.missing_information:
            missing.append(finding)
        if finding.status == FindingStatus.UNVERIFIED or verdict == Verdict.UNSUPPORTED:
            unsupported.append(finding)
        if finding.status == FindingStatus.RISK_IDENTIFIED:
            if verdict == Verdict.SUPPORTED:
                supported.append(finding)
                buckets[role].verified_finding_ids.append(finding.finding_id)
            elif verdict == Verdict.PARTIALLY_SUPPORTED:
                partial.append(finding)
                buckets[role].unverified_finding_ids.append(finding.finding_id)
            else:
                unsupported.append(finding)
                buckets[role].unverified_finding_ids.append(finding.finding_id)

        if finding.status != FindingStatus.RISK_IDENTIFIED:
            continue
        key = _review_dedupe_key(finding)
        related_rules.setdefault(key, set()).update(finding.rule_ids or [finding.rule_id])
        if key not in seen:
            seen[key] = finding

    counts_by_severity: dict[str, int] = {}
    counts_by_role: dict[str, int] = {}
    top_ids: list[str] = []
    deduped_titles: list[str] = []
    overall = Severity.NONE
    overall_ids: list[str] = []

    substantiated = [
        f
        for f in seen.values()
        if _verdict_for(state, f) == Verdict.SUPPORTED
    ]
    potential = [
        f
        for f in seen.values()
        if _verdict_for(state, f) == Verdict.PARTIALLY_SUPPORTED
    ]
    ranking_pool = substantiated or potential
    for finding in sort_findings(list(seen.values())):
        deduped_titles.append(finding.title)
        top_ids.append(finding.finding_id)
        sev_key = finding.severity.value
        counts_by_severity[sev_key] = counts_by_severity.get(sev_key, 0) + 1
        category = category_for_rule(finding.rule_id)
        counts_by_role[category] = counts_by_role.get(category, 0) + 1

    for finding in sort_findings(ranking_pool):
        if _SEVERITY_RANK[finding.severity] > _SEVERITY_RANK[overall]:
            overall = finding.severity
            overall_ids = [finding.finding_id]
        elif finding.severity == overall and overall != Severity.NONE:
            overall_ids.append(finding.finding_id)

    unresolved_material = []
    seen_unresolved: set[str] = set()
    for finding in sort_findings(findings):
        if finding.finding_id in seen_unresolved:
            continue
        if finding_is_unresolved_material(finding):
            unresolved_material.append(finding)
            seen_unresolved.add(finding.finding_id)
    unresolved_level, unresolved_ids = highest_severity(
        material_or_any(unresolved_material)
    )

    policy_failures = [
        f"{o.policy_id}: {o.explanation}"
        for o in evaluate_company_policies(state)
        if o.outcome == PolicyOutcome.FAIL
    ]

    aggregation = RiskAggregation(
        overall_level=overall,
        counts_by_severity=counts_by_severity,
        counts_by_role=counts_by_role,
        top_finding_ids=top_ids[:10],
    )
    return DetailedRiskAggregation(
        buckets=buckets,
        policy_failures=policy_failures,
        deduped_concerns=deduped_titles,
        aggregation=aggregation,
        supported_risk_ids=sorted({f.finding_id for f in supported}),
        partially_supported_risk_ids=sorted({f.finding_id for f in partial}),
        unsupported_claim_ids=sorted({f.finding_id for f in unsupported}),
        unresolved_ambiguity_ids=sorted({f.finding_id for f in ambiguities}),
        missing_information_ids=sorted({f.finding_id for f in missing}),
        overall_level_finding_ids=overall_ids,
        highest_unresolved_severity=unresolved_level,
        unresolved_severity_finding_ids=unresolved_ids,
        groups=groups,
    )
