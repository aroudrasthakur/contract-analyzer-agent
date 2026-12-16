"""Deterministic finding ordering."""

from __future__ import annotations

from contract_analysis.core.models import Finding, Severity, SpecialistRole

_SEVERITY_ORDER = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
    Severity.NONE: 4,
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


def findings_for_role(findings: list[Finding], role: SpecialistRole) -> list[Finding]:
    return sort_findings([f for f in findings if f.agent_role == role])