"""OpenAI Structured Outputs schema generated from StructuredReview."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from typing import Any

from contract_analysis.agents.review_schemas import StructuredReview
from contract_analysis.core.models import UNSCOPED_FINDING_RULE_ID
from contract_analysis.rules import registry
from contract_analysis.tools.review import REVIEW_CALCULATOR_OPERATIONS

SCHEMA_NAME = "contract_review"
_RULE_ID_FIELDS = frozenset({"rule_id"})
_RULE_ID_ARRAY_FIELDS = frozenset({"rule_ids"})


def structured_review_json_schema() -> dict[str, Any]:
    """Return the strict JSON Schema sent to the provider and used as the local contract."""
    raw = StructuredReview.model_json_schema()
    schema = _strictify(deepcopy(raw))
    _inject_rule_id_enums(schema, sorted(registry.ALL_GENERAL_RULE_IDS))
    _allow_unscoped_finding_rule_id(schema)
    _inject_operation_enum(schema, sorted(REVIEW_CALCULATOR_OPERATIONS))
    schema.pop("title", None)
    return schema


def openai_review_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": SCHEMA_NAME,
            "strict": True,
            "schema": structured_review_json_schema(),
        },
    }


def openai_review_text_format() -> dict[str, Any]:
    """Responses API structured-output format for the same review schema."""
    return {
        "type": "json_schema",
        "name": SCHEMA_NAME,
        "strict": True,
        "schema": structured_review_json_schema(),
    }


def schema_fingerprint(schema: dict[str, Any] | None = None) -> str:
    payload = schema if schema is not None else structured_review_json_schema()
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _strictify(node: Any) -> Any:
    if isinstance(node, list):
        return [_strictify(item) for item in node]
    if not isinstance(node, dict):
        return node

    node.pop("default", None)
    node.pop("title", None)

    if "$defs" in node:
        node["$defs"] = {key: _strictify(value) for key, value in node["$defs"].items()}
    if "definitions" in node:
        node["definitions"] = {
            key: _strictify(value) for key, value in node["definitions"].items()
        }

    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        if key in node:
            node[key] = [_strictify(item) for item in node[key]]
    if "items" in node:
        node["items"] = _strictify(node["items"])
    if "additionalProperties" in node and isinstance(node["additionalProperties"], dict):
        node["additionalProperties"] = _strictify(node["additionalProperties"])
    if "properties" in node:
        properties = {key: _strictify(value) for key, value in node["properties"].items()}
        node["properties"] = properties
        node["additionalProperties"] = False
        node["required"] = list(properties.keys())
        node["type"] = "object"
    elif node.get("type") == "object":
        node["additionalProperties"] = False
        node.setdefault("required", list((node.get("properties") or {}).keys()))

    return node


def _inject_rule_id_enums(node: Any, rule_ids: list[str]) -> None:
    if isinstance(node, list):
        for item in node:
            _inject_rule_id_enums(item, rule_ids)
        return
    if not isinstance(node, dict):
        return
    properties = node.get("properties")
    if isinstance(properties, dict):
        for key, value in properties.items():
            if key in _RULE_ID_FIELDS and isinstance(value, dict):
                _set_string_enum(value, rule_ids)
            elif key in _RULE_ID_ARRAY_FIELDS and isinstance(value, dict):
                items = value.get("items")
                if isinstance(items, dict):
                    _set_string_enum(items, rule_ids)
            _inject_rule_id_enums(value, rule_ids)
    for key in ("$defs", "definitions"):
        defs = node.get(key)
        if isinstance(defs, dict):
            for value in defs.values():
                _inject_rule_id_enums(value, rule_ids)
    for key in ("anyOf", "oneOf", "allOf", "items", "prefixItems"):
        if key in node:
            _inject_rule_id_enums(node[key], rule_ids)


def _allow_unscoped_finding_rule_id(schema: dict[str, Any]) -> None:
    """Permit an empty finding rule_id without adding a registry rule identifier."""
    defs = schema.get("$defs") or schema.get("definitions") or {}
    finding = defs.get("FindingReview")
    if not isinstance(finding, dict):
        return
    properties = finding.get("properties")
    if not isinstance(properties, dict):
        return
    rule_id = properties.get("rule_id")
    if not isinstance(rule_id, dict):
        return
    enum_values = rule_id.get("enum")
    if isinstance(enum_values, list) and UNSCOPED_FINDING_RULE_ID not in enum_values:
        rule_id["enum"] = [UNSCOPED_FINDING_RULE_ID, *enum_values]


def _inject_operation_enum(node: Any, operations: list[str]) -> None:
    if isinstance(node, list):
        for item in node:
            _inject_operation_enum(item, operations)
        return
    if not isinstance(node, dict):
        return
    properties = node.get("properties")
    if isinstance(properties, dict) and "operation" in properties:
        operation = properties["operation"]
        if isinstance(operation, dict):
            _set_string_enum(operation, operations)
    for key in ("$defs", "definitions"):
        defs = node.get(key)
        if isinstance(defs, dict):
            for value in defs.values():
                _inject_operation_enum(value, operations)
    for key in ("anyOf", "oneOf", "allOf", "items", "prefixItems"):
        if key in node:
            _inject_operation_enum(node[key], operations)


def _set_string_enum(node: dict[str, Any], rule_ids: list[str]) -> None:
    if "anyOf" in node:
        for option in node["anyOf"]:
            if isinstance(option, dict) and option.get("type") == "string":
                option["enum"] = list(rule_ids)
        return
    node["type"] = "string"
    node["enum"] = list(rule_ids)
