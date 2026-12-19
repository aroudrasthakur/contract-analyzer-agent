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


class ReviewCriterion(BaseModel):
    """One persisted review criterion with a stable identifier."""

    model_config = _BASE

    criterion_id: str
    description: str
    applicability_guidance: str
    evidence_requirements: str
    materiality_guidance: str
    severity_guidance: str
    escalation_guidance: str

    @field_validator(
        "criterion_id",
        "description",
        "applicability_guidance",
        "evidence_requirements",
        "materiality_guidance",
        "severity_guidance",
        "escalation_guidance",
    )
    @classmethod
    def required_text(cls, value: str) -> str:
        return _non_blank_text(value)


class OperationalRule(BaseModel):
    """One general review rule as a detailed operational checklist."""

    model_config = _BASE

    rule_id: str
    name: str
    category: str
    purpose: str
    extraction_requirements: list[str]
    review_criteria: list[ReviewCriterion]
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
        "applicability_criteria",
        "finding_conditions",
        "evidence_requirements",
        "human_escalation_criteria",
    )
    @classmethod
    def required_lists(cls, value: list[str], info) -> list[str]:  # type: ignore[no-untyped-def]
        return _non_empty_text_list(value, field_name=info.field_name)

    @field_validator("review_criteria")
    @classmethod
    def required_criteria(cls, value: list[ReviewCriterion]) -> list[ReviewCriterion]:
        if not value:
            raise ValueError("review_criteria must not be empty")
        ids = [item.criterion_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("criterion_id values must be unique within a rule")
        return value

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
        for criterion in self.review_criteria:
            if not criterion.criterion_id.startswith(f"{self.rule_id}-C"):
                raise ValueError(
                    f"{criterion.criterion_id} must belong to {self.rule_id}"
                )
        return self

    def criterion_ids(self) -> list[str]:
        return [item.criterion_id for item in self.review_criteria]

    def criterion_descriptions(self) -> list[str]:
        return [item.description for item in self.review_criteria]

    def reviewer_payload(self) -> dict[str, object]:
        """Compact operational form passed to the single review agent."""
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "mandatory": self.mandatory,
            "criteria": [
                {"criterion_id": item.criterion_id, "description": item.description}
                for item in self.review_criteria
            ],
        }


class GeneralFindingRequirements(BaseModel):
    """Rulebook-level instructions that apply to every review outcome."""

    model_config = _BASE

    instructions: list[str]
    classifications: dict[str, str]
    confidence_independent_of_severity: bool = True
    severity_guidance: str
    citation_requirements: list[str]
    financial_arithmetic: str
    legal_invalidity_prohibition: str

    @field_validator("instructions", "citation_requirements")
    @classmethod
    def required_lists(cls, value: list[str], info) -> list[str]:  # type: ignore[no-untyped-def]
        return _non_empty_text_list(value, field_name=info.field_name)

    @field_validator(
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
