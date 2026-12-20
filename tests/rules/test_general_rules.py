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
from contract_analysis.rules.schema import (
    CONFIDENCE_LEVELS,
    FINDING_CLASSIFICATIONS,
    POLICY_OUTCOME_NAMES,
)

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


def test_loads_exactly_thirty_one_rules_with_unique_ids() -> None:
    rules = load_general_rules()
    ids = [rule.rule_id for rule in rules]
    assert len(rules) == 31
    assert len(ids) == len(set(ids))
    assert set(ids) == ALL_GENERAL_RULE_IDS
    assert {"OBL-05", "RSK-08", "RSK-09", "RSK-10"} <= set(ids)


def test_operational_rules_are_complete_for_the_single_reviewer() -> None:
    rules = load_operational_rules()
    payloads = operational_rules_for_reviewer()
    assert len(rules) == 31
    assert len(payloads) == 31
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
        assert "applicable" in joined


def test_rulebook_categories_and_finding_requirements() -> None:
    book = load_operational_rulebook()
    assert tuple(book.categories) == RULEBOOK_CATEGORIES
    assert set(book.general_finding_requirements.classifications) == set(
        FINDING_CLASSIFICATIONS
    )
    assert book.general_finding_requirements.confidence_independent_of_severity is True
    assert set(book.general_finding_requirements.confidence_scale) == set(CONFIDENCE_LEVELS)
    assert book.general_finding_requirements.materiality_definition.strip()
    assert book.general_finding_requirements.default_rule_semantics.applicability.strip()
    assert book.tool_and_context_dependencies.instructions
    instructions = " ".join(book.general_finding_requirements.instructions).lower()
    assert "name its rule" in instructions
    assert "not_applicable" in instructions
    assert "statutory" in instructions
    assert "31 rules" in instructions
    severity = book.general_finding_requirements.severity_guidance.lower()
    assert "clear uses none" in severity
    assert "missing and not_applicable use none or low only" in severity
    assert "risk_identified uses low, medium, high or critical" in severity
    policy = book.company_policy_evaluation
    assert set(policy.outcomes) == set(POLICY_OUTCOME_NAMES)
    policy_text = " ".join(policy.instructions).lower()
    assert "separately" in policy_text
    assert "never invent" in policy_text


def test_key_operational_constraints_are_encoded() -> None:
    rules = {rule.rule_id: rule for rule in load_operational_rules()}

    gen_03 = " ".join(
        rules["GEN-03"].review_criteria + rules["GEN-03"].finding_conditions
    ).lower()
    assert "unsigned copy is unenforceable" in gen_03
    assert "authority" in gen_03

    fin_03 = " ".join(rules["FIN-03"].review_criteria).lower()
    assert "interest-rate or fee threshold" in fin_03
    assert "company policy" in fin_03

    fin_04 = " ".join(rules["FIN-04"].review_criteria).lower()
    assert "calculate" in fin_04
    assert "$12,000" in " ".join(rules["FIN-04"].review_criteria)
    assert "$288,000" in " ".join(rules["FIN-04"].review_criteria)
    assert "$300,000" in " ".join(rules["FIN-04"].review_criteria)
    assert "$18,000" in " ".join(rules["FIN-04"].review_criteria)
    assert "unresolved" in fin_04

    lif_02 = " ".join(
        [rules["LIF-02"].purpose]
        + rules["LIF-02"].review_criteria
        + rules["LIF-02"].finding_conditions
    ).lower()
    assert "absence of automatic renewal is not a defect" in lif_02

    lif_03 = " ".join(rules["LIF-03"].review_criteria).lower()
    assert "different notice periods" in lif_03
    assert "general provision and a specific exception" in lif_03

    rsk_01 = " ".join(
        rules["RSK-01"].review_criteria + rules["RSK-01"].finding_conditions
    ).lower()
    assert "carve-out" in rsk_01 or "exceptions" in rsk_01
    assert "asymmetric liability" in rsk_01

    rsk_05 = " ".join(rules["RSK-05"].review_criteria).lower()
    assert "governing law from forum" in rsk_05
    assert "enforceability" in rsk_05

    rsk_07 = " ".join(rules["RSK-07"].review_criteria).lower()
    assert "regulatory obligations" in rsk_07

    cmp_01 = " ".join(
        [rules["CMP-01"].purpose] + rules["CMP-01"].review_criteria
    ).lower()
    assert "every possible clause" in cmp_01
    assert "unreadable" in cmp_01
    cmp_01_rule = next(rule for rule in load_general_rules() if rule.rule_id == "CMP-01")
    assert "absent" in " ".join(cmp_01_rule.criteria).lower()

    cmp_02 = " ".join(rules["CMP-02"].review_criteria).lower()
    assert "overlapping circumstances and incompatible requirements" in cmp_02
    assert "whether the provisions can reasonably coexist" in cmp_02

    cmp_03 = " ".join(rules["CMP-03"].review_criteria).lower()
    assert "unfavorable term is a risk finding" in cmp_03
    assert "unverified" in cmp_03
    assert "ambiguous" in cmp_03
    assert "do not manufacture alternative readings" in cmp_03

    cmp_04 = " ".join(rules["CMP-04"].review_criteria).lower()
    assert "section numbers repeat" in cmp_04
    assert "unavailable for review" in cmp_04

    cmp_05 = " ".join(
        [rules["CMP-05"].purpose] + rules["CMP-05"].review_criteria
    ).lower()
    assert "flag only uncertainty or inconsistency" in cmp_05

    assert rules["OBL-05"].name.lower().startswith("amendments")
    assert rules["RSK-08"].name.lower().startswith("warranties")
    assert rules["RSK-09"].name.lower().startswith("insurance")
    assert "restrictive covenants" in rules["RSK-10"].name.lower()


def test_missing_provision_rules_remain_applicable_by_default_guidance() -> None:
    rules = {rule.rule_id: rule for rule in load_general_rules()}
    lif_03 = rules["LIF-03"]
    assert "applicable" in lif_03.applicability_guidance.lower()
    operational = {rule.rule_id: rule for rule in load_operational_rules()}
    assert "missing" in " ".join(operational["LIF-03"].finding_conditions).lower()
    cmp_01 = rules["CMP-01"]
    joined = " ".join(cmp_01.criteria).lower()
    assert "absent" in joined or "missing" in joined
