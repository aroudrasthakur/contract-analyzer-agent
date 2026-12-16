"""Tests for bundled general review rules."""

from __future__ import annotations

from contract_analysis.core.models import SpecialistRole
from contract_analysis.rules import (
    ALL_GENERAL_RULE_IDS,
    MANDATORY_RULE_IDS,
    load_general_rules,
)
from contract_analysis.rules.registry import expected_agent_for_rule

EXPECTED_OWNERSHIP: dict[str, SpecialistRole] = {
    "GEN-01": SpecialistRole.COMPLETENESS,
    "GEN-02": SpecialistRole.COMPLETENESS,
    "GEN-03": SpecialistRole.COMPLETENESS,
    "FIN-01": SpecialistRole.FINANCIAL,
    "FIN-02": SpecialistRole.FINANCIAL,
    "FIN-03": SpecialistRole.FINANCIAL,
    "FIN-04": SpecialistRole.FINANCIAL,
    "LIF-01": SpecialistRole.LIFECYCLE,
    "LIF-02": SpecialistRole.LIFECYCLE,
    "LIF-03": SpecialistRole.LIFECYCLE,
    "LIF-04": SpecialistRole.LIFECYCLE,
    "OBL-01": SpecialistRole.OBLIGATIONS,
    "OBL-02": SpecialistRole.OBLIGATIONS,
    "OBL-03": SpecialistRole.OBLIGATIONS,
    "OBL-04": SpecialistRole.OBLIGATIONS,
    "RSK-01": SpecialistRole.LEGAL_RISK,
    "RSK-02": SpecialistRole.LEGAL_RISK,
    "RSK-03": SpecialistRole.LEGAL_RISK,
    "RSK-04": SpecialistRole.LEGAL_RISK,
    "RSK-05": SpecialistRole.LEGAL_RISK,
    "RSK-06": SpecialistRole.LEGAL_RISK,
    "RSK-07": SpecialistRole.LEGAL_RISK,
    "CMP-01": SpecialistRole.COMPLETENESS,
    "CMP-02": SpecialistRole.COMPLETENESS,
    "CMP-03": SpecialistRole.COMPLETENESS,
    "CMP-04": SpecialistRole.COMPLETENESS,
    "CMP-05": SpecialistRole.COMPLETENESS,
}


def test_loads_exactly_twenty_seven_rules_with_unique_ids() -> None:
    rules = load_general_rules()
    ids = [rule.rule_id for rule in rules]
    assert len(rules) == 27
    assert len(ids) == len(set(ids))
    assert set(ids) == ALL_GENERAL_RULE_IDS


def test_each_rule_requires_evidence_and_has_criteria() -> None:
    rules = load_general_rules()
    for rule in rules:
        assert rule.requires_evidence is True
        assert rule.criteria
        assert rule.applicability_guidance.strip()
        assert rule.assigned_agent == expected_agent_for_rule(rule.rule_id)


def test_agent_ownership_matches_registry() -> None:
    rules = load_general_rules()
    for rule in rules:
        assert rule.assigned_agent == EXPECTED_OWNERSHIP[rule.rule_id]


def test_mandatory_rule_ids_are_present() -> None:
    rules = load_general_rules()
    loaded = {r.rule_id for r in rules}
    assert MANDATORY_RULE_IDS <= loaded
    assert len(MANDATORY_RULE_IDS) == 8


def test_missing_provision_rules_remain_applicable_by_default_guidance() -> None:
    rules = {r.rule_id: r for r in load_general_rules()}
    lif_03 = rules["LIF-03"]
    assert "missing" in lif_03.applicability_guidance.lower() or lif_03.category == "Contract lifecycle"
    cmp_01 = rules["CMP-01"]
    assert "absent" in " ".join(cmp_01.criteria).lower()