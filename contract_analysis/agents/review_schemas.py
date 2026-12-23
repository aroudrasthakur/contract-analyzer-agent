"""Strict model-facing review schema and graph-facing result objects.

The LLM must satisfy ``StructuredReview``. Internal graph objects such as
``Finding`` are produced only after that schema validates.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractType,
    ConversationMessage,
    CriterionEvaluationStatus,
    ExecutionMetrics,
    Finding,
    FindingStatus,
    RuleAssignment,
    RuleOutcome,
    Severity,
    ToolCall,
    Verdict,
    VerificationResult,
)
from contract_analysis.rules import registry
from contract_analysis.tools.review import REVIEW_CALCULATOR_OPERATIONS

_STRICT = ConfigDict(extra="forbid", strict=True)
_FORBID = ConfigDict(extra="forbid")


class ReviewTurnKind(StrEnum):
    """Primary outcome of one review-agent invocation."""

    TOOL_CALLS = "tool_calls"
    REVIEW_DRAFT = "review_draft"
    CORRECTED_REVIEW = "corrected_review"
    NEEDS_INVESTIGATION = "needs_investigation"
    NEEDS_HUMAN = "needs_human"
    COMPLETE = "complete"
    PARSE_ERROR = "parse_error"
    MODEL_ERROR = "model_error"


class ReviewStatus(StrEnum):
    DRAFT = "draft"
    CORRECTED = "corrected"
    NEEDS_INVESTIGATION = "needs_investigation"
    NEEDS_HUMAN = "needs_human"
    COMPLETE = "complete"


class EvidenceQuote(BaseModel):
    """Quotation supplied by the reviewer. Offsets are resolved in code."""

    model_config = _STRICT

    page_number: int = Field(ge=1, description="One-based page number containing the quotation.")
    exact_quote: str = Field(
        min_length=1,
        description="Verbatim language copied from the original page text.",
    )
    section_id: str | None = Field(
        description="Section identifier when available; otherwise null.",
    )

    @field_validator("exact_quote")
    @classmethod
    def quote_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("exact_quote must not be blank")
        return value


# Back-compat name used by quote-grounding tests.
EvidenceQuoteDraft = EvidenceQuote


class CalculationInput(BaseModel):
    model_config = _STRICT

    name: str = Field(min_length=1, description="Operand name such as a, b, amount, or rate.")
    value: str = Field(min_length=1, description="Decimal operand encoded as a string.")


class CalculationRecordDraft(BaseModel):
    model_config = _STRICT

    operation: str = Field(description="Registered calculator operation name.")
    input_values: list[CalculationInput] = Field(
        description="Typed operand records converted to an internal name/value map.",
    )
    result: str = Field(description="Computed or stated result as a decimal string.")
    unit: str = Field(description="Unit label; empty string when none applies.")
    currency: str = Field(description="Currency code; empty string when none applies.")
    supporting_evidence: list[EvidenceQuote] = Field(
        description="Quotations supporting the calculation inputs.",
    )

    @field_validator("operation")
    @classmethod
    def registered_operation(cls, value: str) -> str:
        if value not in REVIEW_CALCULATOR_OPERATIONS:
            raise ValueError(
                f"operation must be one of {sorted(REVIEW_CALCULATOR_OPERATIONS)}"
            )
        return value


class CriterionAssessmentDraft(BaseModel):
    model_config = _STRICT

    rule_id: str = Field(description="General review rule identifier.")
    criterion_index: int = Field(ge=0, description="Zero-based criterion index.")
    criterion_text: str = Field(min_length=1, description="Criterion text being assessed.")
    evaluation_status: CriterionEvaluationStatus
    explanation: str = Field(min_length=1, description="Why this criterion received that status.")
    supporting_evidence: list[EvidenceQuote]
    missing_information: list[str]

    @field_validator("rule_id")
    @classmethod
    def known_rule_id(cls, value: str) -> str:
        if value not in registry.ALL_GENERAL_RULE_IDS:
            raise ValueError(f"unknown rule_id: {value}")
        return value


class FindingReview(BaseModel):
    model_config = _STRICT

    finding_id: str = Field(min_length=1, description="Stable identifier for this finding.")
    issue_id: str | None = Field(description="Optional related issue identifier.")
    rule_id: str = Field(
        description=(
            "Primary general review rule identifier, or an empty string when "
            "the finding is outside the 31-rule book."
        ),
    )
    rule_ids: list[str] = Field(description="All related general review rule identifiers.")
    title: str = Field(min_length=1, description="Short finding title.")
    observation: str = Field(min_length=1, description="What the contract states or omits.")
    status: FindingStatus
    severity: Severity
    confidence: Confidence
    reasoning: str = Field(min_length=1, description="Why the cited language supports the status.")
    evidence: list[EvidenceQuote]
    related_evidence: list[EvidenceQuote]
    conflicting_evidence: list[EvidenceQuote]
    missing_information: list[str]
    alternative_interpretations: list[str]
    recommended_action: str
    affected_parties: list[str]
    company_policy_ids: list[str]
    criterion_assessments: list[CriterionAssessmentDraft]
    calculation_records: list[CalculationRecordDraft]
    consequences: str
    verification_status: Verdict | None
    human_review_question: str | None

    @field_validator("finding_id", "title", "observation", "reasoning")
    @classmethod
    def nonempty_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be blank")
        return value

    @field_validator("rule_id")
    @classmethod
    def known_rule_id(cls, value: str) -> str:
        if value == "":
            return value
        if value not in registry.ALL_GENERAL_RULE_IDS:
            raise ValueError(f"unknown rule_id: {value}")
        return value

    @field_validator("rule_ids")
    @classmethod
    def known_rule_ids(cls, value: list[str]) -> list[str]:
        unknown = [item for item in value if item not in registry.ALL_GENERAL_RULE_IDS]
        if unknown:
            raise ValueError(f"unknown rule_ids: {unknown}")
        return value


class ClassificationReview(BaseModel):
    model_config = _STRICT

    primary_type: ContractType
    secondary_types: list[ContractType]
    confidence: Confidence
    explanation: str = Field(min_length=1, description="Why this contract type was selected.")
    evidence: list[EvidenceQuote]

    @field_validator("explanation")
    @classmethod
    def explanation_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("explanation must not be blank")
        return value


class RuleAssignmentReview(BaseModel):
    model_config = _STRICT

    rule_id: str = Field(description="General review rule identifier.")
    applicable: bool = Field(description="Whether the rule applies to this contract.")
    applicability_reason: str = Field(
        min_length=1,
        description="Contract-based reason for the applicability decision.",
    )
    supporting_evidence: list[EvidenceQuote]

    @field_validator("rule_id")
    @classmethod
    def known_rule_id(cls, value: str) -> str:
        if value not in registry.ALL_GENERAL_RULE_IDS:
            raise ValueError(f"unknown rule_id: {value}")
        return value

    @field_validator("applicability_reason")
    @classmethod
    def reason_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("applicability_reason must not be blank")
        return value


class RuleOutcomeReview(BaseModel):
    model_config = _STRICT

    rule_id: str = Field(description="General review rule identifier.")
    classification: FindingStatus
    finding_ids: list[str]
    notes: str

    @field_validator("rule_id")
    @classmethod
    def known_rule_id(cls, value: str) -> str:
        if value not in registry.ALL_GENERAL_RULE_IDS:
            raise ValueError(f"unknown rule_id: {value}")
        return value


class VerificationResultReview(BaseModel):
    model_config = _STRICT

    finding_id: str = Field(min_length=1)
    verdict: Verdict
    explanation: str = Field(min_length=1)
    additional_evidence: list[EvidenceQuote]


class StructuredReview(BaseModel):
    """Authoritative model-facing review object. Provider and local validation share this schema."""

    model_config = _STRICT

    classification: ClassificationReview
    rule_applicability: list[RuleAssignmentReview]
    rule_outcomes: list[RuleOutcomeReview]
    findings: list[FindingReview]
    verification_results: list[VerificationResultReview]
    review_status: ReviewStatus
    needs_additional_investigation: bool
    needs_human_judgment: bool
    human_review_questions: list[str]
    investigation_notes: str


# Historical aliases used by materialization helpers.
ClassificationDraft = ClassificationReview
FindingReviewDraft = FindingReview
RuleAssignmentDraft = RuleAssignmentReview
RuleOutcomeDraft = RuleOutcomeReview
VerificationResultDraft = VerificationResultReview
ReviewDraft = StructuredReview


class ReviewAgentResult(BaseModel):
    """
    One review-agent invocation.

    The graph maps these fields onto ReviewState. Routing remains a graph
    decision; the flags below are recommendations and parse/model outcomes.
    """

    model_config = _FORBID

    kind: ReviewTurnKind
    message: ConversationMessage
    messages: list[ConversationMessage] = Field(default_factory=list)
    tool_calls: list[ToolCall] = Field(default_factory=list)
    pending_tool_calls: list[ToolCall] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    classification: ContractClassification | None = None
    rule_applicability: list[RuleAssignment] = Field(default_factory=list)
    rule_outcomes: list[RuleOutcome] = Field(default_factory=list)
    verification_results: list[VerificationResult] = Field(default_factory=list)
    validation_feedback: str = ""
    parse_error: str | None = None
    model_error: str | None = None
    needs_additional_investigation: bool = False
    needs_human_judgment: bool = False
    review_complete: bool = False
    human_review_questions: list[str] = Field(default_factory=list)
    investigation_finding_ids: list[str] = Field(default_factory=list)
    human_review_finding_ids: list[str] = Field(default_factory=list)
    coverage_gaps: list[str] = Field(default_factory=list)
    execution_metrics: ExecutionMetrics | None = None
    request_purpose: str = "review_agent"
    provider_response_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


ReviewStatusLiteral = Literal[
    "draft",
    "corrected",
    "needs_investigation",
    "needs_human",
    "complete",
]
