"""Deterministic risk aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field

from contract_analysis.core.models import (
    Finding,
    FindingStatus,
    RiskAggregation,
    Severity,
    SpecialistRole,
    Verdict,
)
from contract_analysis.core.state import AnalysisState
from contract_analysis.reporting.sorting import sort_findings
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


_SEVERITY_RANK = {
    Severity.NONE: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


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


def aggregate_risks(state: AnalysisState) -> RiskAggregation:
    detailed = aggregate_risks_detailed(state)
    return detailed.aggregation


def aggregate_risks_detailed(state: AnalysisState) -> DetailedRiskAggregation:
    findings = [rec.current for rec in (state.get("findings") or {}).values()]
    risk_findings = [
        f
        for f in findings
        if f.status == FindingStatus.RISK_IDENTIFIED
        and f.severity != Severity.NONE
    ]
    verdicts = {
        fid: vr.verdict for fid, vr in (state.get("verification_results") or {}).items()
    }

    buckets: dict[SpecialistRole, RiskBucket] = {}
    for role in SpecialistRole:
        buckets[role] = RiskBucket(role=role)

    seen: set[tuple[str, str]] = set()
    deduped_titles: list[str] = []
    counts_by_severity: dict[str, int] = {}
    counts_by_role: dict[str, int] = {}
    top_ids: list[str] = []
    overall = Severity.NONE

    for finding in sort_findings(risk_findings):
        key = _dedupe_key(finding)
        bucket = buckets[finding.agent_role]
        bucket.findings.append(finding)
        verified = _is_verified_risk(finding, verdicts)
        if verified:
            bucket.verified_finding_ids.append(finding.finding_id)
        else:
            bucket.unverified_finding_ids.append(finding.finding_id)

        if key not in seen:
            seen.add(key)
            deduped_titles.append(finding.title)
            top_ids.append(finding.finding_id)
            sev_key = finding.severity.value
            counts_by_severity[sev_key] = counts_by_severity.get(sev_key, 0) + 1
            role_key = finding.agent_role.value
            counts_by_role[role_key] = counts_by_role.get(role_key, 0) + 1
            if _SEVERITY_RANK[finding.severity] > _SEVERITY_RANK[overall]:
                overall = finding.severity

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
    )