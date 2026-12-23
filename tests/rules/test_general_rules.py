"""Tests for bundled general review rules."""

from __future__ import annotations

from pathlib import Path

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

GOLDEN_SET_MARKERS = (
    "ambiguous_technology_services_agreement",
    "clean_master_services_agreement",
    "data_operations_services_agreement",
    "equipment_monitoring_agreement",
    "field_support_agreement",
    "asset_tracking_agreement",
    "workflow_maintenance_agreement",
    "platform_assistance_agreement",
    "inventory_processing_agreement",
    "records_conversion_agreement",
    "catalog_management_agreement",
    "customer_analytics_agreement",
    "$12,000",
    "$288,000",
    "$300,000",
    "$18,000",
    "$100,000",
)


def _joined(rule, *fields: str) -> str:
    parts: list[str] = []
    for field in fields:
        value = getattr(rule, field)
        if isinstance(value, list):
            parts.extend(value)
        else:
            parts.append(str(value))
    return " ".join(parts).lower()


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
    assert "empty string" in instructions
    assert "supported" in instructions
    severity = book.general_finding_requirements.severity_guidance.lower()
    assert "clear uses none" in severity
    assert "missing and not_applicable use none or low only" in severity
    assert "risk_identified uses low, medium, high or critical" in severity
    policy = book.company_policy_evaluation
    assert set(policy.outcomes) == set(POLICY_OUTCOME_NAMES)
    policy_text = " ".join(policy.instructions).lower()
    assert "separately" in policy_text
    assert "never invent" in policy_text


def test_classification_definitions_match_semantic_review_standard() -> None:
    classifications = load_operational_rulebook().general_finding_requirements.classifications
    assert "does not establish that the entire contract is safe" in classifications["CLEAR"].lower()
    assert "exposure mechanism" in classifications["RISK_IDENTIFIED"].lower()
    assert "alternative terms might be more favorable" in classifications["RISK_IDENTIFIED"].lower()
    assert "human decision is required" in classifications["AMBIGUOUS"].lower()
    assert "numerical discrepancy" in classifications["AMBIGUOUS"].lower()
    assert "supplied" in classifications["MISSING"].lower()
    assert "fabricate" in classifications["MISSING"].lower()
    assert "authentication" in classifications["UNVERIFIED"].lower()
    assert "unmentioned subject" in classifications["NOT_APPLICABLE"].lower()


def test_key_operational_constraints_are_encoded() -> None:
    rules = {rule.rule_id: rule for rule in load_operational_rules()}

    gen_01 = _joined(rules["GEN-01"], "purpose", "review_criteria", "finding_conditions")
    assert "legal" in gen_01
    assert "defined role" in gen_01 or "defined roles" in gen_01

    gen_03 = _joined(rules["GEN-03"], "review_criteria", "finding_conditions")
    assert "unsigned copy is unenforceable" in gen_03
    assert "authority" in gen_03
    assert "execution defect" in gen_03 or "signature block" in gen_03

    fin_03 = _joined(rules["FIN-03"], "review_criteria")
    assert "interest-rate or fee threshold" in fin_03
    assert "company policy" in fin_03

    fin_04 = _joined(rules["FIN-04"], "review_criteria", "finding_conditions")
    assert "calculate" in fin_04
    assert "one-time" in fin_04
    assert "recurring" in fin_04
    assert "unresolved" in fin_04
    assert "intended amount is unknown" in fin_04

    lif_02 = _joined(rules["LIF-02"], "purpose", "review_criteria", "finding_conditions")
    assert "absence of automatic renewal is not a defect" in lif_02

    lif_03 = _joined(rules["LIF-03"], "review_criteria")
    assert "different notice periods" in lif_03
    assert "general provision and a specific exception" in lif_03

    obl_02 = _joined(rules["OBL-02"], "review_criteria", "extraction_requirements")
    assert "acceptance" in obl_02
    assert "deadline" in obl_02
    assert "operational definition" in obl_02

    obl_05 = _joined(rules["OBL-05"], "review_criteria", "extraction_requirements")
    assert "acknowledgment" in obl_05
    assert "recipient" in obl_05
    assert "deadline" in obl_05

    rsk_01 = _joined(rules["RSK-01"], "review_criteria", "finding_conditions")
    assert "carve-out" in rsk_01 or "exceptions" in rsk_01
    assert "asymmetric liability" in rsk_01
    assert "indemnity" in rsk_01

    rsk_02 = _joined(rules["RSK-02"], "review_criteria", "finding_conditions")
    assert "cap" in rsk_02
    assert "asymmetric" in rsk_02

    rsk_03 = _joined(rules["RSK-03"], "review_criteria", "extraction_requirements")
    assert "ownership" in rsk_03
    assert "delivery" in rsk_03
    assert "acceptance" in rsk_03
    assert "payment" in rsk_03
    assert "retained" in rsk_03

    rsk_04 = _joined(rules["RSK-04"], "review_criteria", "extraction_requirements")
    assert "disclosure" in rsk_04
    assert "permitted use" in rsk_04 or "permitted uses" in rsk_04

    rsk_05 = _joined(rules["RSK-05"], "review_criteria")
    assert "governing law from forum" in rsk_05
    assert "enforceability" in rsk_05

    rsk_07 = _joined(rules["RSK-07"], "review_criteria")
    assert "regulatory obligations" in rsk_07
    assert "commercialization" in rsk_07

    cmp_01 = _joined(rules["CMP-01"], "purpose", "review_criteria", "finding_conditions")
    assert "every possible clause" in cmp_01
    assert "unreadable" in cmp_01
    cmp_01_rule = next(rule for rule in load_general_rules() if rule.rule_id == "CMP-01")
    assert "absent" in " ".join(cmp_01_rule.criteria).lower()

    cmp_02 = _joined(rules["CMP-02"], "review_criteria")
    assert "overlapping circumstances and incompatible requirements" in cmp_02
    assert "whether the provisions can reasonably coexist" in cmp_02
    assert "different numbers alone do not establish conflicting obligations" in cmp_02

    cmp_03 = _joined(rules["CMP-03"], "review_criteria", "finding_conditions")
    assert "unfavorable term is a risk finding" in cmp_03
    assert "unverified" in cmp_03
    assert "ambiguous" in cmp_03
    assert "do not manufacture alternative readings" in cmp_03
    assert "supported" in cmp_03

    cmp_04 = _joined(rules["CMP-04"], "review_criteria")
    assert "section numbers repeat" in cmp_04
    assert "unavailable for review" in cmp_04

    cmp_05 = _joined(rules["CMP-05"], "purpose", "review_criteria")
    assert "flag only uncertainty or inconsistency" in cmp_05
    assert "operational definition" in cmp_05
    assert "acceptance" in cmp_05

    assert rules["OBL-05"].name.lower().startswith("amendments")
    assert rules["RSK-08"].name.lower().startswith("warranties")
    assert rules["RSK-09"].name.lower().startswith("insurance")
    assert "restrictive covenants" in rules["RSK-10"].name.lower()


def test_each_rule_states_clear_and_false_positive_guidance() -> None:
    for rule in load_operational_rules():
        joined = " ".join(rule.finding_conditions).lower()
        assert "clear:" in joined, rule.rule_id
        assert "false positive:" in joined, rule.rule_id


def test_rulebook_does_not_embed_golden_set_answers() -> None:
    yaml_path = Path(__file__).resolve().parents[2] / "contract_analysis" / "rules" / "general_review_rules.yaml"
    yaml_text = yaml_path.read_text(encoding="utf-8").lower()
    for marker in GOLDEN_SET_MARKERS:
        assert marker.lower() not in yaml_text


def test_missing_provision_rules_remain_applicable_by_default_guidance() -> None:
    rules = {rule.rule_id: rule for rule in load_general_rules()}
    lif_03 = rules["LIF-03"]
    assert "applicable" in lif_03.applicability_guidance.lower()
    operational = {rule.rule_id: rule for rule in load_operational_rules()}
    assert "missing" in " ".join(operational["LIF-03"].finding_conditions).lower()
    cmp_01 = rules["CMP-01"]
    joined = " ".join(cmp_01.criteria).lower()
    assert "absent" in joined or "missing" in joined
