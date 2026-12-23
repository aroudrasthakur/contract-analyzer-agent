"""Deterministic human-review scenarios over the existing resume interface."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from contract_analysis.evaluation.policies import repo_root

DEFAULT_SCENARIO_DIR = repo_root() / "evals" / "human_scenarios"


def load_human_scenario(scenario: str | Path, *, scenario_dir: Path | None = None) -> dict[str, Any]:
    directory = scenario_dir or DEFAULT_SCENARIO_DIR
    path = Path(scenario)
    if not path.is_file():
        candidate = directory / f"{scenario}.json"
        if candidate.is_file():
            path = candidate
        else:
            raise FileNotFoundError(f"human decision scenario not found: {scenario}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("scenario_id"):
        raise ValueError("human scenario must include scenario_id")
    data["_source_path"] = str(path)
    return data


def _item_mapping(item: Any) -> Mapping[str, Any]:
    if isinstance(item, Mapping):
        if "review_item" in item and isinstance(item["review_item"], Mapping):
            return item["review_item"]
        return item
    if hasattr(item, "model_dump"):
        return item.model_dump(mode="json")
    raise TypeError("review item must be a mapping or model")


def build_scenario_decisions(
    scenario: Mapping[str, Any],
    pending_items: Sequence[Any],
    *,
    reviewer: str | None = None,
) -> list[dict[str, Any]]:
    """Build resume payloads for pending items. Does not invent review IDs."""
    if scenario.get("resume") is False:
        return []
    default = dict(scenario.get("default_decision") or {})
    per_document = scenario.get("decisions") or []
    decisions: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()
    for raw_item in pending_items:
        item = _item_mapping(raw_item)
        review_id = str(item.get("review_id") or "")
        if not review_id:
            raise ValueError("pending review item is missing review_id")
        chosen = dict(default)
        related_rules = {str(rule) for rule in item.get("related_rule_ids") or []}
        quotes = []
        for evidence in item.get("evidence") or []:
            if isinstance(evidence, Mapping) and evidence.get("exact_quote"):
                quotes.append(str(evidence["exact_quote"]))
        for rule in per_document:
            if not isinstance(rule, Mapping):
                continue
            rule_ids = {str(value) for value in rule.get("related_rule_ids") or []}
            quote_needles = [str(value) for value in rule.get("quotes") or []]
            rule_hit = bool(rule_ids) and bool(rule_ids & related_rules)
            quote_hit = bool(quote_needles) and any(
                needle in quote or quote in needle for needle in quote_needles for quote in quotes
            )
            if rule_hit or quote_hit:
                chosen = {**chosen, **rule}
                break
        decision_type = str(chosen.get("decision_type") or "LEAVE_UNRESOLVED")
        selected = chosen.get("selected_interpretation")
        alternatives = [str(value) for value in item.get("alternative_interpretations") or []]
        if decision_type == "ACCEPT_INTERPRETATION":
            if chosen.get("select") == "first_listed" or not selected:
                if alternatives:
                    selected = alternatives[0]
                else:
                    decision_type = str(chosen.get("fallback_decision_type") or "LEAVE_UNRESOLVED")
                    selected = None
            elif selected not in alternatives:
                raise ValueError(
                    f"ACCEPT_INTERPRETATION for {review_id} requires a listed alternative"
                )
        if decision_type == "LEAVE_UNRESOLVED":
            selected = None
        payload = {
            "review_id": review_id,
            "decision_type": decision_type,
            "selected_interpretation": selected,
            "justification": str(
                chosen.get("justification")
                or (
                    "Left unresolved for further clarification."
                    if decision_type == "LEAVE_UNRESOLVED"
                    else "Evaluation scenario decision."
                )
            ),
            "reviewer": str(reviewer or chosen.get("reviewer") or "evaluation-harness"),
            "timestamp": now,
        }
        if decision_type != "LEAVE_UNRESOLVED" and not payload["selected_interpretation"]:
            raise ValueError(f"{decision_type} requires selected_interpretation")
        decisions.append(payload)
    return decisions
