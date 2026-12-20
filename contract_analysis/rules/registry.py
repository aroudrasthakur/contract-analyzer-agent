"""Stable identifiers and categories for the general review rulebook.

The application uses one review agent. Role helpers map frozen
``ReviewRule.assigned_agent`` metadata. They are not a dispatch key
for the operational rulebook.
"""

from __future__ import annotations

from contract_analysis.core.models import SpecialistRole

CATEGORY_GENERAL = "general contract identification"
CATEGORY_FINANCIAL = "financial"
CATEGORY_LIFECYCLE = "lifecycle"
CATEGORY_OBLIGATIONS = "obligations"
CATEGORY_RISK = "legal and commercial risks"
CATEGORY_COMPLETENESS = "completeness"

RULEBOOK_CATEGORIES: tuple[str, ...] = (
    CATEGORY_GENERAL,
    CATEGORY_FINANCIAL,
    CATEGORY_LIFECYCLE,
    CATEGORY_OBLIGATIONS,
    CATEGORY_RISK,
    CATEGORY_COMPLETENESS,
)

RULE_PREFIX_TO_CATEGORY: dict[str, str] = {
    "GEN": CATEGORY_GENERAL,
    "FIN": CATEGORY_FINANCIAL,
    "LIF": CATEGORY_LIFECYCLE,
    "OBL": CATEGORY_OBLIGATIONS,
    "RSK": CATEGORY_RISK,
    "CMP": CATEGORY_COMPLETENESS,
}

# Frozen core.ReviewRule still stores assigned_agent metadata.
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
        "OBL-05",
        "RSK-01",
        "RSK-02",
        "RSK-03",
        "RSK-04",
        "RSK-05",
        "RSK-06",
        "RSK-07",
        "RSK-08",
        "RSK-09",
        "RSK-10",
        "CMP-01",
        "CMP-02",
        "CMP-03",
        "CMP-04",
        "CMP-05",
    }
)

APPLICABILITY_RULE_IDS: frozenset[str] = ALL_GENERAL_RULE_IDS - MANDATORY_RULE_IDS

RULE_ID_TO_CATEGORY: dict[str, str] = {
    rule_id: RULE_PREFIX_TO_CATEGORY[rule_id.split("-", 1)[0]]
    for rule_id in ALL_GENERAL_RULE_IDS
}


def rule_prefix(rule_id: str) -> str:
    if "-" not in rule_id:
        raise ValueError(f"invalid rule_id format: {rule_id!r}")
    return rule_id.split("-", 1)[0].upper()


def expected_category_for_rule(rule_id: str) -> str:
    prefix = rule_prefix(rule_id)
    category = RULE_PREFIX_TO_CATEGORY.get(prefix)
    if category is None:
        raise ValueError(f"unknown rule prefix for {rule_id!r}")
    return category


def expected_agent_for_rule(rule_id: str) -> SpecialistRole:
    """Return the stored ReviewRule role metadata for ``rule_id``.

    This value is stored metadata. It is not a dispatch key for the
    operational rulebook or the single review agent.
    """
    prefix = rule_prefix(rule_id)
    role = RULE_PREFIX_TO_ROLE.get(prefix)
    if role is None:
        raise ValueError(f"unknown rule prefix for {rule_id!r}")
    return role


def resolve_assigned_agent(code: str) -> SpecialistRole:
    """Map a policy agent code onto SpecialistRole for frozen models."""
    key = code.strip().upper()
    role = AGENT_CODE_TO_ROLE.get(key)
    if role is None:
        raise ValueError(f"unsupported assigned_agent code: {code!r}")
    return role


def compatibility_assigned_agent(rule_id: str) -> SpecialistRole:
    """Fill frozen ReviewRule.assigned_agent when YAML omits role metadata."""
    return expected_agent_for_rule(rule_id)
