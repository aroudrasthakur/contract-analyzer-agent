"""Optional company policy YAML loading and validation."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from contract_analysis.core.models import ContractType, Severity, SpecialistRole
from contract_analysis.rules.registry import resolve_assigned_agent

_BASE = ConfigDict(extra="forbid")


class PolicyLoadError(ValueError):
    """Raised when a company policy file is invalid."""


class PolicyOutcome(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EvaluationType(StrEnum):
    DETERMINISTIC = "deterministic"
    SEMANTIC = "semantic"


SUPPORTED_OPERATORS: frozenset[str] = frozenset(
    {"eq", "ne", "gt", "gte", "lt", "lte", "in", "contains"}
)


class ValidatedCompanyPolicy(BaseModel):
    """User-supplied company policy entry from YAML."""

    model_config = _BASE

    policy_id: str
    name: str
    assigned_agent: SpecialistRole
    applicable_contract_types: list[ContractType]
    criteria: list[str]
    evaluation_type: EvaluationType
    comparison_field: str | None = None
    operator: str | None = None
    expected_value: Any | None = None
    severity: Severity
    rationale: str

    @field_validator("policy_id", "name", "rationale")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("criteria")
    @classmethod
    def criteria_non_empty(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("criteria must not be empty")
        for item in value:
            if not item.strip():
                raise ValueError("criteria entries must not be blank")
        return value

    @field_validator("applicable_contract_types")
    @classmethod
    def at_least_one_type(cls, value: list[ContractType]) -> list[ContractType]:
        if not value:
            raise ValueError("applicable_contract_types must not be empty")
        return value

    @field_validator("operator")
    @classmethod
    def validate_operator(cls, value: str | None) -> str | None:
        if value is None:
            return value
        op = value.strip().lower()
        if op not in SUPPORTED_OPERATORS:
            raise ValueError(f"unsupported operator: {value!r}")
        return op

    @model_validator(mode="after")
    def deterministic_fields(self) -> ValidatedCompanyPolicy:
        if self.evaluation_type == EvaluationType.DETERMINISTIC:
            if not self.comparison_field or not self.comparison_field.strip():
                raise ValueError(
                    "deterministic policies require comparison_field"
                )
            if self.operator is None:
                raise ValueError("deterministic policies require operator")
            if self.expected_value is None:
                raise ValueError("deterministic policies require expected_value")
        else:
            if (
                self.comparison_field is not None
                or self.operator is not None
                or self.expected_value is not None
            ):
                raise ValueError(
                    "semantic policies must not set comparison_field, "
                    "operator, or expected_value"
                )
        return self


class _PolicyDocument(BaseModel):
    model_config = _BASE

    policies: list[ValidatedCompanyPolicy] = Field(default_factory=list)


def _coerce_policy_raw(entry: dict[str, Any]) -> dict[str, Any]:
    data = dict(entry)
    agent_raw = data.get("assigned_agent")
    if isinstance(agent_raw, str):
        data["assigned_agent"] = resolve_assigned_agent(agent_raw)
    types_raw = data.get("applicable_contract_types", [])
    if types_raw and isinstance(types_raw[0], str):
        data["applicable_contract_types"] = [
            ContractType(t) if t in ContractType.__members__ else t
            for t in types_raw
        ]
    eval_raw = data.get("evaluation_type")
    if isinstance(eval_raw, str):
        data["evaluation_type"] = EvaluationType(eval_raw.strip().lower())
    sev_raw = data.get("severity")
    if isinstance(sev_raw, str):
        data["severity"] = Severity(sev_raw.strip().upper())
    return data


def load_company_policies(path: str | Path) -> list[ValidatedCompanyPolicy]:
    """
    Load and validate company policies from a user-supplied YAML file.

    Rejects unsupported operators, invalid configurations, and unsafe YAML tags.
    """
    policy_path = Path(path)
    if not policy_path.is_file():
        raise PolicyLoadError(f"policy file not found: {policy_path}")

    try:
        raw_text = policy_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PolicyLoadError(f"cannot read policy file: {policy_path}") from exc

    try:
        loaded = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise PolicyLoadError(f"invalid YAML in {policy_path}") from exc

    if loaded is None:
        return []
    if not isinstance(loaded, dict):
        raise PolicyLoadError("policy file root must be a mapping")

    policies_raw = loaded.get("policies", loaded.get("company_policies"))
    if policies_raw is None:
        raise PolicyLoadError("policy file must contain a 'policies' list")
    if not isinstance(policies_raw, list):
        raise PolicyLoadError("'policies' must be a list")

    policies: list[ValidatedCompanyPolicy] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(policies_raw):
        if not isinstance(entry, dict):
            raise PolicyLoadError(f"policy entry {index} must be a mapping")
        try:
            coerced = _coerce_policy_raw(entry)
            policy = ValidatedCompanyPolicy.model_validate(coerced)
        except (ValueError, TypeError) as exc:
            raise PolicyLoadError(
                f"invalid policy entry at index {index}: {exc}"
            ) from exc
        if policy.policy_id in seen_ids:
            raise PolicyLoadError(f"duplicate policy_id: {policy.policy_id}")
        seen_ids.add(policy.policy_id)
        policies.append(policy)

    return policies