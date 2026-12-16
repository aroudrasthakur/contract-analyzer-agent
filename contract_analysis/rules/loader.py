"""General review rulebook loading."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from contract_analysis.core.models import ReviewRule, SpecialistRole
from contract_analysis.rules.registry import ALL_GENERAL_RULE_IDS, expected_agent_for_rule

_RULEBOOK_PATH = Path(__file__).resolve().parent / "general_review_rules.yaml"


class RulebookLoadError(RuntimeError):
    """Raised when the bundled rulebook cannot be loaded."""


def _parse_rule(entry: dict[str, Any]) -> ReviewRule:
    data = dict(entry)
    agent = data.get("assigned_agent")
    if isinstance(agent, str):
        data["assigned_agent"] = SpecialistRole(agent.strip().upper())
    return ReviewRule.model_validate(data)


@lru_cache(maxsize=1)
def load_general_rules() -> list[ReviewRule]:
    """Load the bundled general review rules from YAML."""
    if not _RULEBOOK_PATH.is_file():
        raise RulebookLoadError(f"rulebook not found: {_RULEBOOK_PATH}")

    raw = yaml.safe_load(_RULEBOOK_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "rules" not in raw:
        raise RulebookLoadError("rulebook must contain a top-level 'rules' list")

    rules_raw = raw["rules"]
    if not isinstance(rules_raw, list):
        raise RulebookLoadError("'rules' must be a list")

    rules: list[ReviewRule] = []
    seen: set[str] = set()
    for index, entry in enumerate(rules_raw):
        if not isinstance(entry, dict):
            raise RulebookLoadError(f"rule entry {index} must be a mapping")
        try:
            rule = _parse_rule(entry)
        except ValidationError as exc:
            raise RulebookLoadError(f"invalid rule at index {index}: {exc}") from exc
        if rule.rule_id in seen:
            raise RulebookLoadError(f"duplicate rule_id: {rule.rule_id}")
        seen.add(rule.rule_id)
        expected = expected_agent_for_rule(rule.rule_id)
        if rule.assigned_agent != expected:
            raise RulebookLoadError(
                f"{rule.rule_id} assigned_agent {rule.assigned_agent} "
                f"does not match registry ({expected})"
            )
        if not rule.requires_evidence:
            raise RulebookLoadError(f"{rule.rule_id} must require evidence")
        rules.append(rule)

    loaded_ids = {r.rule_id for r in rules}
    if loaded_ids != ALL_GENERAL_RULE_IDS:
        missing = ALL_GENERAL_RULE_IDS - loaded_ids
        extra = loaded_ids - ALL_GENERAL_RULE_IDS
        raise RulebookLoadError(
            f"rulebook ID mismatch; missing={sorted(missing)} extra={sorted(extra)}"
        )

    return sorted(rules, key=lambda r: r.rule_id)