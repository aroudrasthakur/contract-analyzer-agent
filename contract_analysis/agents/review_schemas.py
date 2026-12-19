"""Structured review responses and graph-facing result objects.

The model never returns execution-control fields. Python selects the schema
for each invocation of the same review agent.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from contract_analysis.core.models import (
    Applicability,
    AssessmentStatus,
    CalculationRecord,
    ContractClassification,
    ConversationMessage,
    ExecutionMetrics,
    ExtractedFact,
    Finding,
    FindingSource,
    FindingStatus,
    InterpretationCandidate,
    InvestigationRequest,
    Materiality,
    OpenEndedReviewStatus,
    RuleAssignment,
    RuleOutcome,
    Severity,
    SharedEvidenceEntry,
    ToolCall,
    VerificationResult,
    Verdict,
)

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


class CriterionAssessmentDraft(BaseModel):
    """Conditional criterion assessment. CLEAR needs only the core fields."""

    model_config = _FORBID

    rule_id: str
    criterion_id: str
    applicability: Applicability
    assessment_status: AssessmentStatus
    proposed_outcome: FindingStatus
    reasoning: str
    evidence_refs: list[str] = Field(default_factory=list)
    applicability_explanation: str = ""
    risk_explanation: str = ""
    severity: Severity | None = None
    severity_justification: str = ""
    materiality: Materiality | None = None
    materiality_justification: str = ""
    practical_consequences: str = ""
    unresolved_meaning: str = ""
    competing_interpretations: list[InterpretationCandidate] = Field(default_factory=list)
    information_needed: str = ""
    missing_information: str = ""
    missing_reason: str = ""
    dependency: str = ""
    examination_scope: str = ""
    verification_failure_reason: str = ""
    remaining_deficiency: str = ""
    additional_information_could_help: bool | None = None
    related_fact_references: list[str] = Field(default_factory=list)
    related_finding_references: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def outcome_specific_fields(self) -> CriterionAssessmentDraft:
        if not self.reasoning.strip():
            raise ValueError("reasoning is required")
        if (
            self.applicability == Applicability.NOT_APPLICABLE
            and self.proposed_outcome == FindingStatus.RISK_IDENTIFIED
        ):
            raise ValueError("NOT_APPLICABLE cannot be combined with RISK_IDENTIFIED")
        if (
            self.assessment_status == AssessmentStatus.NOT_EXAMINED
            and self.proposed_outcome == FindingStatus.CLEAR
        ):
            raise ValueError("NOT_EXAMINED cannot be accepted as CLEAR")
        outcome = self.proposed_outcome
        if outcome == FindingStatus.RISK_IDENTIFIED:
            missing = [
                name
                for name, value in (
                    ("risk_explanation", self.risk_explanation),
                    ("severity_justification", self.severity_justification),
                    ("materiality_justification", self.materiality_justification),
                    ("practical_consequences", self.practical_consequences),
                )
                if not str(value).strip()
            ]
            if self.severity is None:
                missing.append("severity")
            if self.materiality is None:
                missing.append("materiality")
            if not self.evidence_refs:
                missing.append("evidence_refs")
            if missing:
                raise ValueError(f"RISK_IDENTIFIED requires {missing}")
        elif outcome == FindingStatus.AMBIGUOUS:
            if not self.unresolved_meaning.strip() and not self.reasoning.strip():
                raise ValueError("AMBIGUOUS requires an explanation of remaining uncertainty")
            if self.materiality is None:
                raise ValueError("AMBIGUOUS requires materiality")
            if not self.materiality_justification.strip():
                raise ValueError("AMBIGUOUS requires materiality_justification")
        elif outcome == FindingStatus.MISSING:
            if not self.missing_information.strip():
                raise ValueError("MISSING requires missing_information")
            if not self.missing_reason.strip():
                raise ValueError("MISSING requires missing_reason")
            if not self.examination_scope.strip():
                raise ValueError("MISSING requires examination_scope")
        elif outcome == FindingStatus.NOT_APPLICABLE:
            if not (self.applicability_explanation or self.reasoning).strip():
                raise ValueError("NOT_APPLICABLE requires a contract-specific explanation")
        elif outcome == FindingStatus.UNVERIFIED:
            if not self.verification_failure_reason.strip() and not self.remaining_deficiency.strip():
                raise ValueError("UNVERIFIED requires a verification failure reason or remaining deficiency")
        if self.severity in {Severity.HIGH, Severity.CRITICAL} and not self.severity_justification.strip():
            raise ValueError("HIGH or CRITICAL severity requires a justification")
        return self


class RulebookAssessmentDraft(BaseModel):
    model_config = _FORBID

    rule_id: str
    criterion_assessments: list[CriterionAssessmentDraft] = Field(default_factory=list)


class FindingDraft(BaseModel):
    model_config = _FORBID

    local_finding_reference: str
    finding_source: FindingSource
    related_rule_ids: list[str] = Field(default_factory=list)
    related_criterion_ids: list[str] = Field(default_factory=list)
    category: str
    finding_type: str
    title: str
    description: str
    proposed_severity: Severity
    severity_justification: str
    materiality: Materiality
    materiality_justification: str
    evidence_refs: list[str] = Field(default_factory=list)
    related_evidence_refs: list[str] = Field(default_factory=list)
    conflicting_evidence_refs: list[str] = Field(default_factory=list)
    calculation_records: list[CalculationRecord] = Field(default_factory=list)
    company_policy_ids: list[str] = Field(default_factory=list)
    related_fact_references: list[str] = Field(default_factory=list)
    contractual_consequences: str = ""
    semantic_uncertainty: str = ""
    interpretation_candidates: list[InterpretationCandidate] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    suggested_resolution: str = ""
    why_additional: str = ""
    semantic_support_verdict: Verdict | None = None
    semantic_support_reason: str = ""

    @model_validator(mode="after")
    def required_justifications(self) -> FindingDraft:
        if not self.local_finding_reference.strip():
            raise ValueError("local_finding_reference is required")
        if not self.title.strip() or not self.description.strip():
            raise ValueError("finding title and description are required")
        if not self.severity_justification.strip():
            raise ValueError("severity_justification is required")
        if not self.materiality_justification.strip():
            raise ValueError("materiality_justification is required")
        if self.proposed_severity in {Severity.HIGH, Severity.CRITICAL} and not self.severity_justification.strip():
            raise ValueError("HIGH or CRITICAL severity requires a material impact justification")
        return self


class ReviewResponse(BaseModel):
    """Initial complete contract review."""

    model_config = _FORBID

    contract_type: str
    contracting_parties: list[str] = Field(default_factory=list)
    extracted_facts: list[ExtractedFact] = Field(default_factory=list)
    rulebook_assessments: list[RulebookAssessmentDraft]
    findings: list[FindingDraft] = Field(default_factory=list)
    evidence: list[SharedEvidenceEntry] = Field(default_factory=list)
    open_ended_review_status: OpenEndedReviewStatus
    open_ended_review_summary: str
    open_ended_findings: list[FindingDraft] = Field(default_factory=list)
    unresolved_questions: list[InvestigationRequest] = Field(default_factory=list)


class FindingRetraction(BaseModel):
    model_config = _FORBID

    finding_id: str
    reason: str


class TargetedReviewResponse(BaseModel):
    """Scoped correction of missing or invalid assessments."""

    model_config = _FORBID

    corrected_criterion_assessments: list[CriterionAssessmentDraft] = Field(default_factory=list)
    missing_criterion_assessments: list[CriterionAssessmentDraft] = Field(default_factory=list)
    corrected_findings: list[FindingDraft] = Field(default_factory=list)
    new_related_findings: list[FindingDraft] = Field(default_factory=list)
    finding_retractions: list[FindingRetraction] = Field(default_factory=list)
    evidence: list[SharedEvidenceEntry] = Field(default_factory=list)
    existing_evidence_ids: list[str] = Field(default_factory=list)
    remaining_unresolved_deficiencies: list[str] = Field(default_factory=list)
    open_ended_review_status: OpenEndedReviewStatus | None = None
    open_ended_review_summary: str = ""


class InvestigationResponse(BaseModel):
    """Targeted semantic investigation or human-information interpretation."""

    model_config = _FORBID

    investigation_question_id: str
    updated_assessments: list[CriterionAssessmentDraft] = Field(default_factory=list)
    supported_interpretation: str = ""
    competing_interpretations: list[InterpretationCandidate] = Field(default_factory=list)
    evidence: list[SharedEvidenceEntry] = Field(default_factory=list)
    existing_evidence_ids: list[str] = Field(default_factory=list)
    affected_findings: list[FindingDraft] = Field(default_factory=list)
    remaining_uncertainty: str = ""
    missing_external_information: str = ""


class ReviewAgentResult(BaseModel):
    """One review-agent invocation. Routing is decided later by Python."""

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
    coverage_gaps: list[str] = Field(default_factory=list)
    execution_metrics: ExecutionMetrics | None = None
    request_purpose: str = "review_agent"
    response_schema: str = "ReviewResponse"
    extra: dict[str, Any] = Field(default_factory=dict)


# Compatibility aliases used while older tests are updated.
ReviewDraft = ReviewResponse
EvidenceQuoteDraft = SharedEvidenceEntry
FindingReviewDraft = FindingDraft
