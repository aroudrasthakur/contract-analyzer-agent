"""Structured operational review-rule schema owned by the rulebook package.

These models are independent of LangGraph routing.
The single review agent consumes ``OperationalRule`` objects. Mapping onto
frozen ``core.ReviewRule`` happens only in the loader.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_BASE = ConfigDict(extra="forbid")

FINDING_CLASSIFICATIONS: tuple[str, ...] = (
    "CLEAR",
    "RISK_IDENTIFIED",
    "MISSING",
    "AMBIGUOUS",
    "NOT_APPLICABLE",
    "UNVERIFIED",
)

POLICY_OUTCOME_NAMES: tuple[str, ...] = (
    "PASS",
    "FAIL",
    "UNKNOWN",
    "NOT_APPLICABLE",
)

CONFIDENCE_LEVELS: tuple[str, ...] = (
    "HIGH",
    "MEDIUM",
    "LOW",
)


def _non_blank_text(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value.strip()


def _non_empty_text_list(value: list[str], *, field_name: str) -> list[str]:
    if not value:
        raise ValueError(f"{field_name} must not be empty")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name} entries must be non-blank strings")
        cleaned.append(item.strip())
    return cleaned


class OperationalRule(BaseModel):
    """One general review rule as a detailed operational checklist."""

    model_config = _BASE

    rule_id: str
    name: str
    category: str
    purpose: str
    extraction_requirements: list[str]
    review_criteria: list[str]
    applicability_criteria: list[str]
    related_rule_ids: list[str]
    finding_conditions: list[str]
    evidence_requirements: list[str]
    human_escalation_criteria: list[str]
    mandatory: bool
    requires_evidence: bool = True

    @field_validator("rule_id", "name", "category", "purpose")
    @classmethod
    def required_text(cls, value: str) -> str:
        return _non_blank_text(value)

    @field_validator(
        "extraction_requirements",
        "review_criteria",
        "applicability_criteria",
        "finding_conditions",
        "evidence_requirements",
        "human_escalation_criteria",
    )
    @classmethod
    def required_lists(cls, value: list[str], info) -> list[str]:  # type: ignore[no-untyped-def]
        return _non_empty_text_list(value, field_name=info.field_name)

    @field_validator("related_rule_ids")
    @classmethod
    def related_ids(cls, value: list[str]) -> list[str]:
        cleaned = _non_empty_text_list(value, field_name="related_rule_ids")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("related_rule_ids must be unique")
        return cleaned

    @model_validator(mode="after")
    def evidence_and_self_reference(self) -> OperationalRule:
        if not self.requires_evidence:
            raise ValueError(f"{self.rule_id} must require evidence")
        if self.rule_id in self.related_rule_ids:
            raise ValueError(f"{self.rule_id} must not list itself as a related rule")
        return self

    def reviewer_payload(self) -> dict[str, object]:
        """Structured form passed to the single review agent."""
        return self.model_dump(mode="json")


class DefaultRuleSemantics(BaseModel):
    """Default applicability, evidence, escalation, and unverified semantics."""

    model_config = _BASE

    applicability: str
    evidence: str
    escalation: str
    unverified: str

    @field_validator("applicability", "evidence", "escalation", "unverified")
    @classmethod
    def required_text(cls, value: str) -> str:
        return _non_blank_text(value)


class ToolAndContextDependencies(BaseModel):
    """How the reviewer may use tools, extraction metadata, and page availability."""

    model_config = _BASE

    instructions: list[str]

    @field_validator("instructions")
    @classmethod
    def required_lists(cls, value: list[str]) -> list[str]:
        return _non_empty_text_list(value, field_name="instructions")


class GeneralFindingRequirements(BaseModel):
    """Rulebook-level instructions that apply to every review outcome."""

    model_config = _BASE

    instructions: list[str]
    materiality_definition: str
    default_rule_semantics: DefaultRuleSemantics
    classifications: dict[str, str]
    confidence_independent_of_severity: bool = True
    confidence_scale: dict[str, str]
    severity_guidance: str
    citation_requirements: list[str]
    financial_arithmetic: str
    legal_invalidity_prohibition: str

    @field_validator("instructions", "citation_requirements")
    @classmethod
    def required_lists(cls, value: list[str], info) -> list[str]:  # type: ignore[no-untyped-def]
        return _non_empty_text_list(value, field_name=info.field_name)

    @field_validator(
        "materiality_definition",
        "severity_guidance",
        "financial_arithmetic",
        "legal_invalidity_prohibition",
    )
    @classmethod
    def required_text(cls, value: str) -> str:
        return _non_blank_text(value)

    @field_validator("classifications")
    @classmethod
    def known_classifications(cls, value: dict[str, str]) -> dict[str, str]:
        missing = [name for name in FINDING_CLASSIFICATIONS if name not in value]
        extra = [name for name in value if name not in FINDING_CLASSIFICATIONS]
        if missing or extra:
            raise ValueError(
                "classifications must be exactly "
                f"{list(FINDING_CLASSIFICATIONS)}; missing={missing} extra={extra}"
            )
        for name, text in value.items():
            if not str(text).strip():
                raise ValueError(f"classification {name} must have a non-blank description")
        return {name: str(value[name]).strip() for name in FINDING_CLASSIFICATIONS}

    @field_validator("confidence_scale")
    @classmethod
    def known_confidence_levels(cls, value: dict[str, str]) -> dict[str, str]:
        missing = [name for name in CONFIDENCE_LEVELS if name not in value]
        extra = [name for name in value if name not in CONFIDENCE_LEVELS]
        if missing or extra:
            raise ValueError(
                "confidence_scale must be exactly "
                f"{list(CONFIDENCE_LEVELS)}; missing={missing} extra={extra}"
            )
        for name, text in value.items():
            if not str(text).strip():
                raise ValueError(f"confidence {name} must have a non-blank description")
        return {name: str(value[name]).strip() for name in CONFIDENCE_LEVELS}


class CompanyPolicyGuidance(BaseModel):
    """Instructions for optional company-policy evaluation."""

    model_config = _BASE

    instructions: list[str]
    allowed_requirement_topics: list[str]
    outcomes: dict[str, str]
    outcome_requirements: list[str]

    @field_validator("instructions", "allowed_requirement_topics", "outcome_requirements")
    @classmethod
    def required_lists(cls, value: list[str], info) -> list[str]:  # type: ignore[no-untyped-def]
        return _non_empty_text_list(value, field_name=info.field_name)

    @field_validator("outcomes")
    @classmethod
    def known_outcomes(cls, value: dict[str, str]) -> dict[str, str]:
        missing = [name for name in POLICY_OUTCOME_NAMES if name not in value]
        extra = [name for name in value if name not in POLICY_OUTCOME_NAMES]
        if missing or extra:
            raise ValueError(
                "policy outcomes must be exactly "
                f"{list(POLICY_OUTCOME_NAMES)}; missing={missing} extra={extra}"
            )
        for name, text in value.items():
            if not str(text).strip():
                raise ValueError(f"policy outcome {name} must have a non-blank description")
        return {name: str(value[name]).strip() for name in POLICY_OUTCOME_NAMES}


class OperationalRulebook(BaseModel):
    """Complete bundled rulebook consumed by the single reviewer."""

    model_config = _BASE

    rulebook_version: str
    categories: list[str]
    tool_and_context_dependencies: ToolAndContextDependencies
    general_finding_requirements: GeneralFindingRequirements
    company_policy_evaluation: CompanyPolicyGuidance
    rules: list[OperationalRule] = Field(default_factory=list)

    @field_validator("rulebook_version")
    @classmethod
    def version_non_blank(cls, value: str) -> str:
        return _non_blank_text(value)

    @field_validator("categories")
    @classmethod
    def categories_non_empty(cls, value: list[str]) -> list[str]:
        return _non_empty_text_list(value, field_name="categories")
