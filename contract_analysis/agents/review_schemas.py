"""D-owned structured review drafts and graph-facing result objects.

Core models stay frozen. Extra routing flags live here so the graph can map
them onto ReviewState without changing Phase 1 contracts.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ConversationMessage,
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

_IGNORE = ConfigDict(extra="ignore")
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


class EvidenceQuoteDraft(BaseModel):
    """Quotation supplied by the reviewer. Offsets are resolved in code."""

    model_config = _IGNORE

    page_number: int = 1
    exact_quote: str = ""
    section_id: str = ""
    chunk_id: str = ""
    start_offset: int | None = None
    end_offset: int | None = None


class CalculationRecordDraft(BaseModel):
    model_config = _IGNORE

    operation: str = ""
    input_values: dict[str, str] = Field(default_factory=dict)
    result: str = ""
    unit: str = ""
    currency: str = ""
    supporting_evidence: list[EvidenceQuoteDraft] = Field(default_factory=list)


class FindingReviewDraft(BaseModel):
    model_config = _IGNORE

    finding_id: str | None = None
    issue_id: str | None = None
    task_id: str = "review"
    rule_id: str = ""
    rule_ids: list[str] = Field(default_factory=list)
    title: str = ""
    observation: str = ""
    status: FindingStatus = FindingStatus.UNVERIFIED
    severity: Severity = Severity.NONE
    confidence: Confidence = Confidence.LOW
    reasoning: str = ""
    evidence: list[EvidenceQuoteDraft] = Field(default_factory=list)
    related_evidence: list[EvidenceQuoteDraft] = Field(default_factory=list)
    conflicting_evidence: list[EvidenceQuoteDraft] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    alternative_interpretations: list[str] = Field(default_factory=list)
    recommended_action: str = ""
    affected_parties: list[str] = Field(default_factory=list)
    company_policy_ids: list[str] = Field(default_factory=list)
    criterion_assessments: list[dict[str, Any]] = Field(default_factory=list)
    calculation_records: list[CalculationRecordDraft] = Field(default_factory=list)
    consequences: str = ""
    verification_status: Verdict | None = None
    human_review_question: str = ""


class ClassificationDraft(BaseModel):
    model_config = _IGNORE

    primary_type: str = "UNKNOWN"
    secondary_types: list[str] = Field(default_factory=list)
    confidence: str = "LOW"
    explanation: str = ""
    evidence: list[EvidenceQuoteDraft] = Field(default_factory=list)


class RuleAssignmentDraft(BaseModel):
    model_config = _IGNORE

    rule_id: str
    applicable: bool = True
    applicability_reason: str = ""
    supporting_evidence: list[EvidenceQuoteDraft] = Field(default_factory=list)


class RuleOutcomeDraft(BaseModel):
    model_config = _IGNORE

    rule_id: str
    classification: FindingStatus = FindingStatus.UNVERIFIED
    finding_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class VerificationResultDraft(BaseModel):
    model_config = _IGNORE

    finding_id: str
    verdict: Verdict
    explanation: str = ""
    additional_evidence: list[EvidenceQuoteDraft] = Field(default_factory=list)


class ReviewDraft(BaseModel):
    """Loose structured review payload returned by the model."""

    model_config = _IGNORE

    classification: ClassificationDraft | None = None
    rule_applicability: list[RuleAssignmentDraft] = Field(default_factory=list)
    rule_outcomes: list[RuleOutcomeDraft] = Field(default_factory=list)
    findings: list[FindingReviewDraft] = Field(default_factory=list)
    verification_results: list[VerificationResultDraft] = Field(default_factory=list)
    review_status: str = ""
    needs_additional_investigation: bool = False
    needs_human_judgment: bool = False
    human_review_questions: list[str] = Field(default_factory=list)
    investigation_notes: str = ""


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
    extra: dict[str, Any] = Field(default_factory=dict)
