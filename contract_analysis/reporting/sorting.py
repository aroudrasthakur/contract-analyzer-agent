"""Deterministic finding ordering."""

from __future__ import annotations

from contract_analysis.core.models import Finding, Severity
from contract_analysis.rules.registry import RULE_PREFIX_TO_CATEGORY

_SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
    Severity.NONE: 4,
}

_PREFIX_TO_REPORT_BUCKET = {
    "FIN": "financial",
    "OBL": "obligations",
    "RSK": "legal_risk",
    "LIF": "lifecycle",
    "CMP": "completeness",
    "GEN": "completeness",
}


def sort_findings(findings: list[Finding]) -> list[Finding]:
    return sorted(
        findings,
        key=lambda f: (
            _SEVERITY_ORDER.get(f.severity, 99),
            f.rule_id,
            f.finding_id,
        ),
    )


def rule_prefix(rule_id: str) -> str:
    if "-" in rule_id:
        return rule_id.split("-", 1)[0].upper()
    return rule_id[:3].upper()


def category_for_rule(rule_id: str) -> str:
    return RULE_PREFIX_TO_CATEGORY.get(rule_prefix(rule_id), "unclassified")


def report_bucket_for_finding(finding: Finding) -> str:
    prefix = rule_prefix(finding.rule_id)
    return _PREFIX_TO_REPORT_BUCKET.get(prefix, "completeness")


def findings_for_category_bucket(
    findings: list[Finding], bucket: str
) -> list[Finding]:
    return sort_findings(
        [f for f in findings if report_bucket_for_finding(f) == bucket]
    )
