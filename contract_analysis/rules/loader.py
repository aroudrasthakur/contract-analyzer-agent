"""General review rulebook loading."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from contract_analysis.core.models import ReviewRule
from contract_analysis.rules.registry import (
    ALL_GENERAL_RULE_IDS,
    MANDATORY_RULE_IDS,
    RULEBOOK_CATEGORIES,
    compatibility_assigned_agent,
    expected_category_for_rule,
)
from contract_analysis.rules.schema import OperationalRule, OperationalRulebook

_RULEBOOK_PATH = Path(__file__).resolve().parent / "general_review_rules.yaml"

_REQUIRED_RULE_FIELDS: tuple[str, ...] = (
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
    "mandatory",
)


class RulebookLoadError(RuntimeError):
    """Raised when the bundled rulebook cannot be loaded."""


def _read_rulebook_mapping() -> dict[str, Any]:
    if not _RULEBOOK_PATH.is_file():
        raise RulebookLoadError(f"rulebook not found: {_RULEBOOK_PATH}")
    raw = yaml.safe_load(_RULEBOOK_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "rules" not in raw:
        raise RulebookLoadError("rulebook must contain a top-level 'rules' list")
    return raw


def _review_rule_criteria(rule: OperationalRule) -> list[str]:
    """Flatten operational checklist fields for frozen ReviewRule.criteria."""
    criteria: list[str] = []
    for group in (
        rule.extraction_requirements,
        rule.review_criteria,
        rule.finding_conditions,
    ):
        for item in group:
            if item not in criteria:
                criteria.append(item)
    return criteria


def _to_review_rule(rule: OperationalRule) -> ReviewRule:
    """Map an operational rule onto frozen core.ReviewRule.

    ``assigned_agent`` is filled only here as stored metadata.
    It is not a dispatch key for the operational rulebook.
    """
    return ReviewRule(
        rule_id=rule.rule_id,
        category=rule.category,
        name=rule.name,
        assigned_agent=compatibility_assigned_agent(rule.rule_id),
        criteria=_review_rule_criteria(rule),
        applicability_guidance=" ".join(rule.applicability_criteria),
        requires_evidence=rule.requires_evidence,
    )


def _parse_operational_rule(entry: dict[str, Any], index: int) -> OperationalRule:
    data = dict(entry)
    # Assigned-agent metadata is optional and ignored for the operational checklist.
    data.pop("assigned_agent", None)
    missing = [field for field in _REQUIRED_RULE_FIELDS if field not in data]
    if missing:
        raise RulebookLoadError(
            f"rule entry {index} is missing required fields: {missing}"
        )
    try:
        return OperationalRule.model_validate(data)
    except ValidationError as exc:
        raise RulebookLoadError(f"invalid rule at index {index}: {exc}") from exc


def _validate_rulebook(book: OperationalRulebook) -> None:
    if tuple(book.categories) != RULEBOOK_CATEGORIES:
        raise RulebookLoadError(
            "rulebook categories must be exactly "
            f"{list(RULEBOOK_CATEGORIES)}; got {book.categories}"
        )

    seen: set[str] = set()
    for rule in book.rules:
        if rule.rule_id in seen:
            raise RulebookLoadError(f"duplicate rule_id: {rule.rule_id}")
        seen.add(rule.rule_id)
        expected_category = expected_category_for_rule(rule.rule_id)
        if rule.category != expected_category:
            raise RulebookLoadError(
                f"{rule.rule_id} category {rule.category!r} does not match "
                f"{expected_category!r}"
            )
        expected_mandatory = rule.rule_id in MANDATORY_RULE_IDS
        if rule.mandatory != expected_mandatory:
            raise RulebookLoadError(
                f"{rule.rule_id} mandatory={rule.mandatory} does not match "
                f"registry ({expected_mandatory})"
            )
        unknown_related = [
            related for related in rule.related_rule_ids if related not in ALL_GENERAL_RULE_IDS
        ]
        if unknown_related:
            raise RulebookLoadError(
                f"{rule.rule_id} related_rule_ids contain unknown ids: {unknown_related}"
            )
        if rule.mandatory:
            joined = " ".join(rule.applicability_criteria).lower()
            if "never" not in joined or "not_applicable" not in joined:
                raise RulebookLoadError(
                    f"{rule.rule_id} is mandatory and must state that it is never "
                    "marked NOT_APPLICABLE"
                )
        else:
            joined = " ".join(rule.applicability_criteria).lower()
            if "applicable" not in joined:
                raise RulebookLoadError(
                    f"{rule.rule_id} must state when the optional rule is applicable"
                )

    loaded_ids = {rule.rule_id for rule in book.rules}
    if loaded_ids != ALL_GENERAL_RULE_IDS:
        missing = ALL_GENERAL_RULE_IDS - loaded_ids
        extra = loaded_ids - ALL_GENERAL_RULE_IDS
        raise RulebookLoadError(
            f"rulebook ID mismatch; missing={sorted(missing)} extra={sorted(extra)}"
        )
    if not MANDATORY_RULE_IDS <= loaded_ids:
        raise RulebookLoadError("mandatory rules are missing from the rulebook")
    instructions = " ".join(book.general_finding_requirements.instructions).lower()
    if "missing language" not in instructions or "scope reason" not in instructions:
        raise RulebookLoadError(
            "general finding requirements must state that missing language is not "
            "a scope reason for NOT_APPLICABLE"
        )
    severity = book.general_finding_requirements.severity_guidance.lower()
    if "clear uses none" not in severity:
        raise RulebookLoadError("severity guidance must state that CLEAR uses NONE")
    if "missing" not in severity or "none or low" not in severity:
        raise RulebookLoadError(
            "severity guidance must state that MISSING uses NONE or LOW only"
        )
    if "risk_identified" not in severity:
        raise RulebookLoadError(
            "severity guidance must state that RISK_IDENTIFIED uses LOW or higher"
        )


@lru_cache(maxsize=1)
def load_operational_rulebook() -> OperationalRulebook:
    """Load the complete operational rulebook, including finding and policy guidance."""
    raw = _read_rulebook_mapping()
    rules_raw = raw["rules"]
    if not isinstance(rules_raw, list):
        raise RulebookLoadError("'rules' must be a list")

    parsed_rules: list[OperationalRule] = []
    for index, entry in enumerate(rules_raw):
        if not isinstance(entry, dict):
            raise RulebookLoadError(f"rule entry {index} must be a mapping")
        parsed_rules.append(_parse_operational_rule(entry, index))

    payload = {
        "rulebook_version": raw.get("rulebook_version", ""),
        "categories": raw.get("categories", []),
        "tool_and_context_dependencies": raw.get("tool_and_context_dependencies"),
        "general_finding_requirements": raw.get("general_finding_requirements"),
        "company_policy_evaluation": raw.get("company_policy_evaluation"),
        "rules": parsed_rules,
    }
    try:
        book = OperationalRulebook.model_validate(payload)
    except ValidationError as exc:
        raise RulebookLoadError(f"invalid rulebook document: {exc}") from exc
    _validate_rulebook(book)
    ordered = sorted(book.rules, key=lambda rule: rule.rule_id)
    return book.model_copy(update={"rules": ordered})


def load_operational_rules() -> list[OperationalRule]:
    """Return all operational rules for the single review agent."""
    return list(load_operational_rulebook().rules)


def operational_rules_for_reviewer() -> list[dict[str, object]]:
    """Structured payloads for every general rule, independent of orchestration."""
    return [rule.reviewer_payload() for rule in load_operational_rules()]


@lru_cache(maxsize=1)
def load_general_rules() -> list[ReviewRule]:
    """Load bundled rules as frozen core.ReviewRule objects."""
    return [_to_review_rule(rule) for rule in load_operational_rules()]
