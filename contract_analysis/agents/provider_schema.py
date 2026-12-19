"""Strict OpenAI wire schemas, kept separate from application-domain models.

OpenAI requires closed objects and every property to be required. Nullable
optional fields are converted back to omitted/defaulted Pydantic fields.
CLEAR and NOT_APPLICABLE assessments have a compact alternative so that a
92-criterion review does not have to emit every adverse-outcome-only field.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

from contract_analysis.agents.review_schemas import (
    InvestigationResponse, ReviewResponse, TargetedReviewResponse,
)

RESPONSE_MODELS = {
    model.__name__: model
    for model in (ReviewResponse, TargetedReviewResponse, InvestigationResponse)
}

WIRE_SCHEMA_VERSION = "strict-review-wire-1"


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    if schema.get("type") == "null" or any(
        option.get("type") == "null" for option in schema.get("anyOf", [])
    ):
        return schema
    return {"anyOf": [schema, {"type": "null"}]}


def _strict(schema: dict[str, Any]) -> dict[str, Any]:
    out = {key: deepcopy(value) for key, value in schema.items()
           if key not in {"default", "title", "$defs", "properties", "items", "anyOf", "required", "additionalProperties"}}
    if "$defs" in schema:
        out["$defs"] = {name: _strict(value) for name, value in schema["$defs"].items()}
    if "anyOf" in schema:
        out["anyOf"] = [_strict(option) for option in schema["anyOf"]]
    if "items" in schema:
        out["items"] = _strict(schema["items"])
    if schema.get("type") == "object":
        # CalculationRecord.input_values is the sole arbitrary string-key map.
        # Represent it as an array of closed key/value objects on the wire.
        if isinstance(schema.get("additionalProperties"), dict):
            if schema["additionalProperties"] != {"type": "string"}:
                raise ValueError("Unsupported dynamic map in review schema")
            return {
                "type": "array",
                "description": "Named calculation inputs; each name must occur only once.",
                "items": {
                    "type": "object", "additionalProperties": False,
                    "properties": {"key": {"type": "string"}, "value": {"type": "string"}},
                    "required": ["key", "value"],
                },
            }
        required = set(schema.get("required", []))
        out["properties"] = {
            key: _strict(value) if key in required else _nullable(_strict(value))
            for key, value in schema.get("properties", {}).items()
        }
        out["required"] = list(out["properties"])
        out["additionalProperties"] = False
    return out


def provider_response_format(schema_name: str) -> dict[str, Any]:
    raw = RESPONSE_MODELS[schema_name].model_json_schema()
    schema = _strict(raw)
    definitions = schema.get("$defs", {})
    full = definitions.get("CriterionAssessmentDraft")
    if full:
        core_keys = [
            "rule_id", "criterion_id", "applicability", "assessment_status",
            "proposed_outcome", "reasoning", "evidence_refs",
        ]
        compact = deepcopy(full)
        compact["description"] = "Compact, definitively assessed CLEAR or NOT_APPLICABLE criterion."
        compact["properties"] = {key: deepcopy(full["properties"][key]) for key in core_keys}
        compact["required"] = core_keys
        compact["properties"]["applicability"] = {
            "type": "string", "enum": ["APPLICABLE", "NOT_APPLICABLE"]
        }
        compact["properties"]["assessment_status"] = {"type": "string", "enum": ["ASSESSED"]}
        compact["properties"]["proposed_outcome"] = {
            "type": "string", "enum": ["CLEAR", "NOT_APPLICABLE"]
        }
        definitions["CriterionAssessmentDraft"] = {"anyOf": [compact, full]}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "strict": True,
            "schema": schema,
            "description": (
                "Use the compact criterion branch for definitive clear/excluded criteria. "
                "For optional fields not relevant to the result, use null. "
                "For calculations, input_values is an array of named key/value pairs."
            ),
        },
    }


def normalize_wire_payload(schema_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Decode wire-specific nulls and map arrays; never drop unknown fields."""
    original = RESPONSE_MODELS[schema_name].model_json_schema()
    definitions = original.get("$defs", {})

    def walk(value: Any, schema: dict[str, Any]) -> Any:
        if "$ref" in schema:
            return walk(value, definitions[schema["$ref"].rsplit("/", 1)[-1]])
        if value is None:
            return None
        if isinstance(schema.get("additionalProperties"), dict) and isinstance(value, list):
            result: dict[str, str] = {}
            for item in value:
                if (not isinstance(item, dict) or set(item) != {"key", "value"}
                        or not isinstance(item["key"], str) or not isinstance(item["value"], str)
                        or item["key"] in result):
                    raise ValueError("Calculation input_values must contain unique string key/value pairs")
                result[item["key"]] = item["value"]
            return result
        if "anyOf" in schema:
            # Pydantic's optional models/arrays use anyOf with a null branch.
            non_null = [option for option in schema["anyOf"] if option.get("type") != "null"]
            if len(non_null) == 1:
                return walk(value, non_null[0])
        if isinstance(value, list) and "items" in schema:
            return [walk(item, schema["items"]) for item in value]
        if isinstance(value, dict) and "properties" in schema:
            required = set(schema.get("required", []))
            return {
                key: walk(item, schema["properties"].get(key, {}))
                for key, item in value.items()
                if not (item is None and key in schema["properties"] and key not in required)
            }
        return value

    return walk(payload, original)
