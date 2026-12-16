"""Fixed agent routing for general review rule IDs."""

from __future__ import annotations

from contract_analysis.core.models import SpecialistRole

RULE_PREFIX_TO_ROLE: dict[str, SpecialistRole] = {
    "GEN": SpecialistRole.COMPLETENESS,
    "CMP": SpecialistRole.COMPLETENESS,
    "FIN": SpecialistRole.FINANCIAL,
    "OBL": SpecialistRole.OBLIGATIONS,
    "RSK": SpecialistRole.LEGAL_RISK,
    "LIF": SpecialistRole.LIFECYCLE,
}

AGENT_CODE_TO_ROLE: dict[str, SpecialistRole] = {
    "GEN": SpecialistRole.COMPLETENESS,
    "CMP": SpecialistRole.COMPLETENESS,
    "FIN": SpecialistRole.FINANCIAL,
    "OBL": SpecialistRole.OBLIGATIONS,
    "RSK": SpecialistRole.LEGAL_RISK,
    "LIF": SpecialistRole.LIFECYCLE,
    **{role.value: role for role in SpecialistRole},
}

MANDATORY_RULE_IDS: frozenset[str] = frozenset(
    {
        "GEN-01",
        "GEN-02",
        "GEN-03",
        "CMP-01",
        "CMP-02",
        "CMP-03",
        "CMP-04",
        "CMP-05",
    }
)

ALL_GENERAL_RULE_IDS: frozenset[str] = frozenset(
    {
        "GEN-01",
        "GEN-02",
        "GEN-03",
        "FIN-01",
        "FIN-02",
        "FIN-03",
        "FIN-04",
        "LIF-01",
        "LIF-02",
        "LIF-03",
        "LIF-04",
        "OBL-01",
        "OBL-02",
        "OBL-03",
        "OBL-04",
        "RSK-01",
        "RSK-02",
        "RSK-03",
        "RSK-04",
        "RSK-05",
        "RSK-06",
        "RSK-07",
        "CMP-01",
        "CMP-02",
        "CMP-03",
        "CMP-04",
        "CMP-05",
    }
)


def rule_prefix(rule_id: str) -> str:
    if "-" not in rule_id:
        raise ValueError(f"invalid rule_id format: {rule_id!r}")
    return rule_id.split("-", 1)[0].upper()


def expected_agent_for_rule(rule_id: str) -> SpecialistRole:
    prefix = rule_prefix(rule_id)
    role = RULE_PREFIX_TO_ROLE.get(prefix)
    if role is None:
        raise ValueError(f"unknown rule prefix for {rule_id!r}")
    return role


def resolve_assigned_agent(code: str) -> SpecialistRole:
    key = code.strip().upper()
    role = AGENT_CODE_TO_ROLE.get(key)
    if role is None:
        raise ValueError(f"unsupported assigned_agent code: {code!r}")
    return role