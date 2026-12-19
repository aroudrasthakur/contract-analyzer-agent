"""Tests for bundled general review rules."""

from __future__ import annotations

from contract_analysis.core.models import ReviewRule
from contract_analysis.rules import (
    ALL_GENERAL_RULE_IDS,
    APPLICABILITY_RULE_IDS,
    MANDATORY_RULE_IDS,
    RULEBOOK_CATEGORIES,
    load_general_rules,
    load_operational_rulebook,
    load_operational_rules,
    operational_rules_for_reviewer,
)
from contract_analysis.rules.registry import expected_category_for_rule
from contract_analysis.rules.schema import FINDING_CLASSIFICATIONS, POLICY_OUTCOME_NAMES

REQUIRED_OPERATIONAL_FIELDS = (
    "rule_id",
    "name",
    "category",
    "purpose",
    "extraction_requirements",
    "review_criteria",
    "applicability_criteria",
    "related_rule_ids",
    "finding_conditions",
    "evidence_requirements",
    "human_escalation_criteria",
)


def test_loads_exactly_twenty_seven_rules_with_unique_ids() -> None:
    rules = load_general_rules()
    ids = [rule.rule_id for rule in rules]
    assert len(rules) == 27
    assert len(ids) == len(set(ids))
    assert set(ids) == ALL_GENERAL_RULE_IDS


def test_operational_rules_are_complete_for_the_single_reviewer() -> None:
    rules = load_operational_rules()
    payloads = operational_rules_for_reviewer()
    assert len(rules) == 27
    assert len(payloads) == 27
    assert {rule.rule_id for rule in rules} == ALL_GENERAL_RULE_IDS
    for rule, payload in zip(rules, payloads, strict=True):
        dumped = rule.model_dump()
        for field in REQUIRED_OPERATIONAL_FIELDS:
            assert dumped[field]
        assert "assigned_agent" not in dumped
        assert "assigned_agent" not in payload
        assert rule.requires_evidence is True
        assert rule.category == expected_category_for_rule(rule.rule_id)
        assert rule.category in RULEBOOK_CATEGORIES
        assert set(rule.related_rule_ids) <= ALL_GENERAL_RULE_IDS
        assert rule.rule_id not in rule.related_rule_ids


def test_review_rule_mapping_fills_stored_agent_metadata() -> None:
    operational = {rule.rule_id: rule for rule in load_operational_rules()}
    mapped = load_general_rules()
    for rule in mapped:
        assert isinstance(rule, ReviewRule)
        assert rule.requires_evidence is True
        assert rule.criteria
        assert rule.applicability_guidance.strip()
        source = operational[rule.rule_id]
        assert rule.name == source.name
        assert rule.category == source.category
        assert rule.assigned_agent is not None


def test_mandatory_rule_ids_are_present() -> None:
    rules = load_operational_rules()
    loaded = {rule.rule_id: rule for rule in rules}
    assert MANDATORY_RULE_IDS <= set(loaded)
    assert len(MANDATORY_RULE_IDS) == 8
    for rule_id in MANDATORY_RULE_IDS:
        assert loaded[rule_id].mandatory is True
        joined = " ".join(loaded[rule_id].applicability_criteria).lower()
        assert "never" in joined
        assert "not_applicable" in joined
    for rule_id in APPLICABILITY_RULE_IDS:
        assert loaded[rule_id].mandatory is False
        joined = " ".join(loaded[rule_id].applicability_criteria).lower()
        assert "not sufficient" in joined


def test_rulebook_categories_and_finding_requirements() -> None:
    book = load_operational_rulebook()
    assert tuple(book.categories) == RULEBOOK_CATEGORIES
    assert set(book.general_finding_requirements.classifications) == set(
        FINDING_CLASSIFICATIONS
    )
    assert book.general_finding_requirements.confidence_independent_of_severity is True
    instructions = " ".join(book.general_finding_requirements.instructions).lower()
    assert "corresponding rule" in instructions
    assert "not_applicable" in instructions
    assert "statutory" in instructions
    policy = book.company_policy_evaluation
    assert set(policy.outcomes) == set(POLICY_OUTCOME_NAMES)
    policy_text = " ".join(policy.instructions).lower()
    assert "separately" in policy_text
    assert "do not invent" in policy_text


def test_key_operational_constraints_are_encoded() -> None:
    rules = {rule.rule_id: rule for rule in load_operational_rules()}

    gen_03 = " ".join(
        [item.description for item in rules["GEN-03"].review_criteria]
        + rules["GEN-03"].finding_conditions
    ).lower()
    assert "unsigned copy is legally unenforceable" in gen_03
    assert "authority" in gen_03

    fin_03 = " ".join(item.description for item in rules["FIN-03"].review_criteria).lower()
    assert "interest-rate or fee threshold" in fin_03
    assert "company policy" in fin_03

    fin_04_text = " ".join(item.description for item in rules["FIN-04"].review_criteria)
    fin_04 = fin_04_text.lower()
    assert "decimal" in fin_04
    assert "$12,000" in fin_04_text
    assert "$288,000" in fin_04_text
    assert "$300,000" in fin_04_text
    assert "$18,000" in fin_04_text
    assert "unresolved" in fin_04

    lif_02 = " ".join(
        [item.description for item in rules["LIF-02"].review_criteria]
        + rules["LIF-02"].finding_conditions
    ).lower()
    assert "absence of automatic renewal as a defect" in lif_02

    lif_03 = " ".join(item.description for item in rules["LIF-03"].review_criteria).lower()
    assert "different notice periods" in lif_03
    assert "general provision and a specific exception" in lif_03

    rsk_01 = " ".join(
        [item.description for item in rules["RSK-01"].review_criteria]
        + rules["RSK-01"].finding_conditions
    ).lower()
    assert "carve-out" in rsk_01 or "exceptions" in rsk_01
    assert "asymmetric liability" in rsk_01

    rsk_05 = " ".join(item.description for item in rules["RSK-05"].review_criteria).lower()
    assert "governing law from forum" in rsk_05
    assert "enforceability" in rsk_05

    rsk_07 = " ".join(item.description for item in rules["RSK-07"].review_criteria).lower()
    assert "regulatory obligations" in rsk_07

    cmp_01 = " ".join(item.description for item in rules["CMP-01"].review_criteria).lower()
    assert "every possible clause" in cmp_01
    assert "unavailable" in cmp_01
    cmp_01 = next(rule for rule in load_general_rules() if rule.rule_id == "CMP-01")
    assert "absent" in " ".join(cmp_01.criteria).lower()

    cmp_02 = " ".join(item.description for item in rules["CMP-02"].review_criteria).lower()
    assert "overlapping circumstances and incompatible requirements" in cmp_02
    assert "determine whether the provisions can reasonably coexist" in cmp_02

    cmp_03 = " ".join(item.description for item in rules["CMP-03"].review_criteria).lower()
    assert "unfavorable term is a risk finding" in cmp_03
    assert "unverified finding" in cmp_03
    assert "ambiguity finding" in cmp_03
    assert "do not manufacture alternative interpretations" in cmp_03

    cmp_04 = " ".join(item.description for item in rules["CMP-04"].review_criteria).lower()
    assert "recurring section numbers" in cmp_04
    assert "unavailable for review" in cmp_04

    cmp_05 = " ".join(item.description for item in rules["CMP-05"].review_criteria).lower()
    assert "flag only consequential uncertainty or inconsistency" in cmp_05


def test_missing_provision_rules_remain_applicable_by_default_guidance() -> None:
    rules = {rule.rule_id: rule for rule in load_general_rules()}
    lif_03 = rules["LIF-03"]
    assert "missing" in lif_03.applicability_guidance.lower()
    cmp_01 = rules["CMP-01"]
    joined = " ".join(cmp_01.criteria).lower()
    assert "absent" in joined or "missing" in joined
