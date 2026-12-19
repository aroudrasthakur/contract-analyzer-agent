"""Shared Pydantic data models for contract analysis."""

from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_DOCUMENT_ID_PATTERN = re.compile(r"^[a-f0-9]{64}$")

_BASE = ConfigDict(extra="forbid")
_FROZEN = ConfigDict(extra="forbid", frozen=True)


class ExtractionStatus(StrEnum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    UNREADABLE = "UNREADABLE"


class SpecialistRole(StrEnum):
    FINANCIAL = "FINANCIAL"
    OBLIGATIONS = "OBLIGATIONS"
    LEGAL_RISK = "LEGAL_RISK"
    LIFECYCLE = "LIFECYCLE"
    COMPLETENESS = "COMPLETENESS"


class ContractType(StrEnum):
    SERVICE_AGREEMENT = "SERVICE_AGREEMENT"
    MASTER_SERVICE_AGREEMENT = "MASTER_SERVICE_AGREEMENT"
    NON_DISCLOSURE_AGREEMENT = "NON_DISCLOSURE_AGREEMENT"
    LEASE = "LEASE"
    EMPLOYMENT_AGREEMENT = "EMPLOYMENT_AGREEMENT"
    PURCHASE_AGREEMENT = "PURCHASE_AGREEMENT"
    LICENSE_AGREEMENT = "LICENSE_AGREEMENT"
    SOFTWARE_AS_A_SERVICE_AGREEMENT = "SOFTWARE_AS_A_SERVICE_AGREEMENT"
    DISTRIBUTION_AGREEMENT = "DISTRIBUTION_AGREEMENT"
    PARTNERSHIP_AGREEMENT = "PARTNERSHIP_AGREEMENT"
    HYBRID = "HYBRID"
    UNKNOWN = "UNKNOWN"


class Confidence(StrEnum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class FindingStatus(StrEnum):
    CLEAR = "CLEAR"
    RISK_IDENTIFIED = "RISK_IDENTIFIED"
    MISSING = "MISSING"
    AMBIGUOUS = "AMBIGUOUS"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNVERIFIED = "UNVERIFIED"


class Severity(StrEnum):
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class IssueType(StrEnum):
    MISSING_RULE_EVALUATION = "MISSING_RULE_EVALUATION"
    MISSING_CHUNK_COVERAGE = "MISSING_CHUNK_COVERAGE"
    INVALID_CITATION = "INVALID_CITATION"
    UNSUPPORTED_CONCLUSION = "UNSUPPORTED_CONCLUSION"
    MISSING_INFORMATION = "MISSING_INFORMATION"
    OVERLOOKED_EXCEPTION = "OVERLOOKED_EXCEPTION"
    CONTRADICTION = "CONTRADICTION"
    AMBIGUITY = "AMBIGUITY"
    INVALID_APPLICABILITY = "INVALID_APPLICABILITY"
    INCOMPLETE_ANALYSIS = "INCOMPLETE_ANALYSIS"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    EXTRACTION_FAILURE = "EXTRACTION_FAILURE"
    UNSUPPORTED_INPUT = "UNSUPPORTED_INPUT"


class Verdict(StrEnum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    AMBIGUOUS = "AMBIGUOUS"


class DecisionType(StrEnum):
    ACCEPT_INTERPRETATION = "ACCEPT_INTERPRETATION"
    PROVIDE_INTERPRETATION = "PROVIDE_INTERPRETATION"
    LEAVE_UNRESOLVED = "LEAVE_UNRESOLVED"


class OverallStatus(StrEnum):
    COMPLETE = "COMPLETE"
    COMPLETE_WITH_UNRESOLVED_ISSUES = "COMPLETE_WITH_UNRESOLVED_ISSUES"
    INCOMPLETE = "INCOMPLETE"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class AnalysisRunStatus(StrEnum):
    """Lifecycle of one review thread. Distinct from the report's overall status."""

    IN_PROGRESS = "IN_PROGRESS"
    AWAITING_HUMAN = "AWAITING_HUMAN"
    COMPLETE = "COMPLETE"
    INCOMPLETE = "INCOMPLETE"
    FAILED = "FAILED"


class AnalysisPhase(StrEnum):
    """Node the simplified graph is in or last completed."""

    PARSE_DOCUMENT = "parse_document"
    INITIALIZE_REVIEW = "initialize_review"
    LOOKUP_VALIDATED_CACHE = "lookup_validated_cache"
    LOAD_VALIDATED_CACHE = "load_validated_cache"
    REVIEW_AGENT = "review_agent"
    EXECUTE_TOOLS = "execute_tools"
    VALIDATE_REVIEW = "validate_review"
    PREPARE_HUMAN_REVIEW = "prepare_human_review"
    HUMAN_REVIEW_INTERRUPT = "human_review_interrupt"
    RECORD_HUMAN_DECISIONS = "record_human_decisions"
    GENERATE_REPORT = "generate_report"


class CitationMatchStatus(StrEnum):
    """Whether a quote matches original page text. Independent of semantic support."""

    UNCHECKED = "UNCHECKED"
    EXACT = "EXACT"
    NOT_FOUND = "NOT_FOUND"


class HumanResolutionStatus(StrEnum):
    NOT_REQUIRED = "NOT_REQUIRED"
    PENDING = "PENDING"
    ACCEPTED = "ACCEPTED"
    PROVIDED = "PROVIDED"
    UNRESOLVED = "UNRESOLVED"


ARCHITECTURE_VERSION = "3"


class Applicability(StrEnum):
    APPLICABLE = "APPLICABLE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNKNOWN = "UNKNOWN"


class AssessmentStatus(StrEnum):
    ASSESSED = "ASSESSED"
    NOT_EXAMINED = "NOT_EXAMINED"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"


class Materiality(StrEnum):
    NON_MATERIAL = "NON_MATERIAL"
    MATERIAL = "MATERIAL"
    UNKNOWN = "UNKNOWN"


class FindingSource(StrEnum):
    RULEBOOK = "RULEBOOK"
    OPEN_ENDED = "OPEN_ENDED"
    BOTH = "BOTH"


class InterpretationType(StrEnum):
    EXPLICIT = "EXPLICIT"
    INFERRED = "INFERRED"
    UNCERTAIN = "UNCERTAIN"


class OpenEndedReviewStatus(StrEnum):
    ASSESSED = "ASSESSED"
    NOT_EXAMINED = "NOT_EXAMINED"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"


class CoverageState(StrEnum):
    NOT_EXAMINED = "NOT_EXAMINED"
    ASSESSMENT_RECEIVED = "ASSESSMENT_RECEIVED"
    VALIDATION_FAILED = "VALIDATION_FAILED"
    ASSESSED = "ASSESSED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    UNVERIFIED = "UNVERIFIED"


class RoutingAction(StrEnum):
    EXECUTE_TOOLS = "EXECUTE_TOOLS"
    REPAIR_RESPONSE = "REPAIR_RESPONSE"
    INVESTIGATE_TARGETED = "INVESTIGATE_TARGETED"
    REQUEST_HUMAN_REVIEW = "REQUEST_HUMAN_REVIEW"
    GENERATE_REPORT = "GENERATE_REPORT"
    FAIL_ANALYSIS = "FAIL_ANALYSIS"


class InvestigationSource(StrEnum):
    CONTRACT = "CONTRACT"
    AVAILABLE_TOOL = "AVAILABLE_TOOL"
    COMPANY_POLICY = "COMPANY_POLICY"
    HUMAN = "HUMAN"
    UNAVAILABLE = "UNAVAILABLE"


class ResponseSchemaName(StrEnum):
    REVIEW = "ReviewResponse"
    TARGETED = "TargetedReviewResponse"
    INVESTIGATION = "InvestigationResponse"


class CriterionEvaluationStatus(StrEnum):
    SATISFIED = "SATISFIED"
    PARTIALLY_SATISFIED = "PARTIALLY_SATISFIED"
    NOT_SATISFIED = "NOT_SATISFIED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    UNKNOWN = "UNKNOWN"


def _validate_document_id(value: str) -> str:
    if not _DOCUMENT_ID_PATTERN.match(value):
        raise ValueError("document_id must be a 64-character lowercase hex SHA-256 hash")
    return value


def _validate_span_offsets(start: int, end: int) -> None:
    if start < 0 or end <= start:
        raise ValueError("requires 0 <= start_offset < end_offset")


class ExtractionWarning(BaseModel):
    """Structured extraction warning. ``page_number`` is one-based when page-specific."""

    model_config = _BASE

    code: str
    message: str
    page_number: int | None = None

    @field_validator("code", "message")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("page_number")
    @classmethod
    def page_number_positive(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("page_number must be one-based and >= 1")
        return value


class Page(BaseModel):
    model_config = _FROZEN

    page_number: int
    text: str
    extraction_status: ExtractionStatus

    @field_validator("page_number")
    @classmethod
    def page_number_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("page_number must be one-based and >= 1")
        return value


class Document(BaseModel):
    model_config = _BASE

    document_id: str
    filename: str
    page_count: int
    pages: list[Page]
    extraction_warnings: list[str] = Field(default_factory=list)
    extraction_warning_details: list[ExtractionWarning] = Field(default_factory=list)
    normalized_content_hash: str = ""
    parser_id: str = "pymupdf"
    parser_config: dict[str, str] = Field(default_factory=dict)

    @field_validator("document_id")
    @classmethod
    def validate_doc_id(cls, value: str) -> str:
        return _validate_document_id(value)

    @field_validator("filename")
    @classmethod
    def filename_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("filename must not be blank")
        return value

    @model_validator(mode="after")
    def validate_pages(self) -> Document:
        if self.page_count < 1:
            raise ValueError("page_count must be >= 1")
        if len(self.pages) != self.page_count:
            raise ValueError("pages length must equal page_count")
        expected = list(range(1, self.page_count + 1))
        actual = [p.page_number for p in self.pages]
        if actual != expected:
            raise ValueError("pages must be contiguous one-based from 1 to page_count")
        return self


class ReviewRule(BaseModel):
    model_config = _BASE

    rule_id: str
    category: str
    name: str
    assigned_agent: SpecialistRole
    criteria: list[str]
    applicability_guidance: str
    requires_evidence: bool


class Evidence(BaseModel):
    model_config = _FROZEN

    document_id: str
    chunk_id: str = ""
    section_id: str = ""
    page_number: int
    exact_quote: str
    start_offset: int
    end_offset: int
    citation_match: CitationMatchStatus = CitationMatchStatus.UNCHECKED

    @field_validator("document_id")
    @classmethod
    def validate_doc_id(cls, value: str) -> str:
        return _validate_document_id(value)

    @model_validator(mode="after")
    def validate_quote_and_offsets(self) -> Evidence:
        _validate_span_offsets(self.start_offset, self.end_offset)
        if not self.exact_quote.strip():
            raise ValueError("exact_quote must not be blank")
        if len(self.exact_quote) != self.end_offset - self.start_offset:
            raise ValueError("exact_quote length must match end_offset - start_offset")
        if self.page_number < 1:
            raise ValueError("page_number must be >= 1")
        return self


class RuleAssignment(BaseModel):
    model_config = _BASE

    rule_id: str
    applicable: bool
    applicability_reason: str
    initial_chunk_ids: list[str] = Field(default_factory=list)
    supporting_evidence: list[Evidence] = Field(default_factory=list)


class ContractClassification(BaseModel):
    model_config = _BASE

    primary_type: ContractType
    secondary_types: list[ContractType] = Field(default_factory=list)
    confidence: Confidence
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)


class CriterionAssessment(BaseModel):
    model_config = _BASE

    rule_id: str
    criterion_index: int = 0
    criterion_id: str = ""
    criterion_text: str = ""
    evaluation_status: CriterionEvaluationStatus = CriterionEvaluationStatus.UNKNOWN
    explanation: str = ""
    supporting_evidence: list[Evidence] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    applicability: Applicability = Applicability.UNKNOWN
    assessment_status: AssessmentStatus = AssessmentStatus.NOT_EXAMINED
    proposed_outcome: FindingStatus = FindingStatus.UNVERIFIED
    reasoning: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    materiality: Materiality = Materiality.UNKNOWN
    materiality_justification: str = ""
    severity: Severity | None = None
    severity_justification: str = ""
    coverage_state: CoverageState = CoverageState.NOT_EXAMINED

    @field_validator("criterion_index")
    @classmethod
    def non_negative_index(cls, value: int) -> int:
        if value < 0:
            raise ValueError("criterion_index must be >= 0")
        return value


class CalculationRecord(BaseModel):
    model_config = _BASE

    operation: str
    input_values: dict[str, str]
    result: str
    unit: str = ""
    currency: str = ""
    supporting_evidence: list[Evidence] = Field(default_factory=list)


class Finding(BaseModel):
    model_config = _BASE

    finding_id: str
    task_id: str = "review"
    agent_role: SpecialistRole | None = None
    rule_id: str
    title: str
    observation: str
    status: FindingStatus
    severity: Severity
    reasoning: str
    evidence: list[Evidence] = Field(default_factory=list)
    related_chunk_ids: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    alternative_interpretations: list[str] = Field(default_factory=list)
    recommended_action: str = ""
    affected_parties: list[str] = Field(default_factory=list)
    company_policy_ids: list[str] = Field(default_factory=list)
    criterion_assessments: list[CriterionAssessment] = Field(default_factory=list)
    reviewed_chunk_ids: list[str] = Field(default_factory=list)
    search_record_ids: list[str] = Field(default_factory=list)
    calculation_records: list[CalculationRecord] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)
    confidence: Confidence = Confidence.LOW
    consequences: str = ""
    related_evidence: list[Evidence] = Field(default_factory=list)
    conflicting_evidence: list[Evidence] = Field(default_factory=list)
    verification_status: Verdict | None = None
    semantic_support_verdict: Verdict | None = None
    semantic_support_reason: str = ""
    human_resolution: HumanResolutionStatus = HumanResolutionStatus.NOT_REQUIRED
    finding_source: FindingSource = FindingSource.RULEBOOK
    materiality: Materiality = Materiality.UNKNOWN
    materiality_justification: str = ""
    related_criterion_ids: list[str] = Field(default_factory=list)
    local_finding_reference: str = ""
    retracted: bool = False

    @model_validator(mode="after")
    def validate_status_severity_evidence(self) -> Finding:
        if self.rule_id and self.rule_id not in self.rule_ids:
            self.rule_ids = [self.rule_id, *self.rule_ids]
        if self.status == FindingStatus.RISK_IDENTIFIED:
            if self.severity == Severity.NONE:
                raise ValueError("RISK_IDENTIFIED requires severity above NONE")
            if not self.evidence:
                raise ValueError("RISK_IDENTIFIED requires at least one evidence item")
        elif self.status in (
            FindingStatus.CLEAR,
            FindingStatus.NOT_APPLICABLE,
        ):
            if self.severity not in (Severity.NONE, Severity.LOW):
                raise ValueError(
                    f"{self.status} allows severity NONE or LOW only"
                )
        cited = [*self.evidence, *self.related_evidence, *self.conflicting_evidence]
        doc_ids = {e.document_id for e in cited}
        if len(doc_ids) > 1:
            raise ValueError("all evidence must belong to a single document")
        return self


class FindingRevision(BaseModel):
    model_config = _BASE

    revision: int
    finding: Finding
    recorded_at: datetime | None = None


class FindingRecord(BaseModel):
    model_config = _BASE

    finding_id: str
    current_revision: int
    current: Finding
    history: list[FindingRevision] = Field(default_factory=list)

    @model_validator(mode="after")
    def ids_align(self) -> FindingRecord:
        if self.finding_id != self.current.finding_id:
            raise ValueError("finding_id must match current.finding_id")
        if self.current_revision < 1:
            raise ValueError("current_revision must be >= 1")
        return self


class ValidationIssue(BaseModel):
    model_config = _BASE

    issue_id: str
    finding_id: str | None = None
    rule_id: str | None = None
    issue_type: IssueType
    explanation: str
    related_chunk_ids: list[str] = Field(default_factory=list)
    suggested_followup: str = ""
    requires_human_review: bool = False


class VerificationResult(BaseModel):
    model_config = _BASE

    finding_id: str
    verdict: Verdict
    explanation: str
    additional_evidence: list[Evidence] = Field(default_factory=list)
    validation_issues: list[ValidationIssue] = Field(default_factory=list)


class HumanReviewItem(BaseModel):
    model_config = _BASE

    review_id: str
    related_criterion_ids: list[str] = Field(default_factory=list)
    related_policy_ids: list[str] = Field(default_factory=list)
    related_finding_ids: list[str] = Field(default_factory=list)
    related_rule_ids: list[str] = Field(default_factory=list)
    issue_type: IssueType
    title: str
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    related_sections: list[str] = Field(default_factory=list)
    investigations_performed: list[str] = Field(default_factory=list)
    alternative_interpretations: list[str] = Field(default_factory=list)
    implications: str = ""
    recommended_action: str = ""


class HumanDecision(BaseModel):
    model_config = _BASE

    review_id: str
    decision_type: DecisionType
    selected_interpretation: str | None = None
    justification: str
    reviewer: str
    timestamp: datetime

    @field_validator("justification", "reviewer")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("timestamp")
    @classmethod
    def timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            raise ValueError("timestamp must be timezone-aware")
        return value

    @model_validator(mode="after")
    def decision_interpretation_rules(self) -> HumanDecision:
        if self.decision_type == DecisionType.PROVIDE_INTERPRETATION:
            if not self.selected_interpretation or not self.selected_interpretation.strip():
                raise ValueError(
                    "PROVIDE_INTERPRETATION requires selected_interpretation"
                )
        if self.decision_type == DecisionType.LEAVE_UNRESOLVED:
            if self.selected_interpretation is not None:
                raise ValueError("LEAVE_UNRESOLVED must not set selected_interpretation")
        return self


class ExecutionMetrics(BaseModel):
    """
    Observability counters for one review.

    This model has no quotas. Do not add call, token, time, or retry limits here.
    """

    model_config = _BASE

    llm_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    review_iterations: int = 0
    validation_passes: int = 0
    active_seconds: float = 0.0
    estimated_cost_usd: float | None = None
    recursion_limit: int | None = None
    provider_error: str | None = None

    @field_validator(
        "llm_calls",
        "tool_calls",
        "input_tokens",
        "output_tokens",
        "review_iterations",
        "validation_passes",
    )
    @classmethod
    def non_negative_counter(cls, value: int) -> int:
        if value < 0:
            raise ValueError("counter must be >= 0")
        return value

    @field_validator("active_seconds")
    @classmethod
    def non_negative_active_seconds(cls, value: float) -> float:
        if value < 0:
            raise ValueError("active_seconds must be >= 0")
        return value


class RuleCoverageEntry(BaseModel):
    model_config = _BASE

    rule_id: str
    evaluated: bool
    finding_ids: list[str] = Field(default_factory=list)
    status_summary: str = ""
    criterion_ids: list[str] = Field(default_factory=list)


class CriterionCoverageEntry(BaseModel):
    model_config = _BASE

    rule_id: str
    criterion_id: str
    coverage_state: CoverageState = CoverageState.NOT_EXAMINED
    proposed_outcome: FindingStatus | None = None
    applicability: Applicability = Applicability.UNKNOWN
    assessment_status: AssessmentStatus = AssessmentStatus.NOT_EXAMINED


class ContractReport(BaseModel):
    model_config = _BASE

    analysis_id: str
    document_id: str
    filename: str
    classification: ContractClassification
    executive_summary: str
    financial_findings: list[Finding] = Field(default_factory=list)
    obligations_findings: list[Finding] = Field(default_factory=list)
    legal_risk_findings: list[Finding] = Field(default_factory=list)
    lifecycle_findings: list[Finding] = Field(default_factory=list)
    completeness_findings: list[Finding] = Field(default_factory=list)
    rule_coverage: list[RuleCoverageEntry] = Field(default_factory=list)
    verified_findings: list[Finding] = Field(default_factory=list)
    unresolved_findings: list[Finding] = Field(default_factory=list)
    human_decisions: list[HumanDecision] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    execution_metrics: ExecutionMetrics
    overall_analysis_status: OverallStatus
    contracting_parties: list[str] = Field(default_factory=list)
    criterion_coverage: list[CriterionCoverageEntry] = Field(default_factory=list)
    open_ended_findings: list[Finding] = Field(default_factory=list)
    analysis_fingerprint: str = ""
    cache_status: str = "fresh"
    identified_risk_count: int = 0
    unresolved_ambiguity: bool = False
    incomplete_coverage: bool = False
    unverified_evidence: bool = False

    @field_validator("document_id")
    @classmethod
    def validate_doc_id(cls, value: str) -> str:
        return _validate_document_id(value)


class CompanyPolicy(BaseModel):
    model_config = _BASE

    policy_id: str
    name: str
    category: str
    assigned_agent: SpecialistRole
    requirements: list[str]
    applicability_guidance: str
    severity_if_unmet: Severity


class RiskAggregation(BaseModel):
    model_config = _BASE

    overall_level: Severity
    counts_by_severity: dict[str, int] = Field(default_factory=dict)
    counts_by_role: dict[str, int] = Field(default_factory=dict)
    top_finding_ids: list[str] = Field(default_factory=list)


class FinancialAmount(BaseModel):
    """Structured monetary value for deterministic calculations."""

    model_config = _FROZEN

    value: Decimal
    currency: str = "USD"

    @field_validator("currency")
    @classmethod
    def currency_code(cls, value: str) -> str:
        if len(value) != 3 or not value.isalpha():
            raise ValueError("currency must be a 3-letter code")
        return value.upper()


class RuleOutcome(BaseModel):
    """Result of applying one general review rule. Keyed by rule_id in state."""

    model_config = _BASE

    rule_id: str
    classification: FindingStatus
    finding_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class ToolCall(BaseModel):
    """One tool request from the review agent. Serializable; not a live client."""

    model_config = _BASE

    tool_call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Result of one tool call, keyed by tool_call_id."""

    model_config = _BASE

    tool_call_id: str
    name: str
    ok: bool = True
    content: str = ""


class ConversationMessage(BaseModel):
    """Resumable chat turn. Do not store provider client objects here."""

    model_config = _BASE

    role: str
    content: str = ""
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)

    @field_validator("role")
    @classmethod
    def known_role(cls, value: str) -> str:
        if value not in {"system", "user", "assistant", "tool"}:
            raise ValueError("role must be system, user, assistant, or tool")
        return value


class ReviewTurn(BaseModel):
    """
    One model interaction.

    ``tool_calls`` routes the graph to execute_tools.
    ``findings`` routes the graph to validate_review.
    The graph executes one of those paths per turn; it does not run a second loop.
    """

    model_config = _BASE

    message: ConversationMessage
    response_problem: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    classification: ContractClassification | None = None
    rule_applicability: list[RuleAssignment] = Field(default_factory=list)
    rule_outcomes: list[RuleOutcome] = Field(default_factory=list)


class SharedEvidenceEntry(BaseModel):
    """Response-local evidence supplied by the model. Python assigns the stable id."""

    model_config = _BASE

    local_evidence_ref: str
    page_number: int
    section_label: str | None = None
    exact_quote: str
    start_offset: int | None = None
    end_offset: int | None = None

    @field_validator("local_evidence_ref", "exact_quote")
    @classmethod
    def non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("page_number")
    @classmethod
    def page_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError("page_number must be >= 1")
        return value


class VerifiedEvidence(BaseModel):
    model_config = _BASE

    evidence_id: str
    document_id: str
    page_number: int
    start_offset: int
    end_offset: int
    exact_quote: str
    section_label: str | None = None
    citation_verified: bool = True


class ExtractedFact(BaseModel):
    model_config = _BASE

    local_fact_reference: str
    fact_type: str
    subject: str
    predicate: str
    raw_value: str
    normalized_value: str | None = None
    unit: str | None = None
    responsible_party: str | None = None
    beneficiary_party: str | None = None
    conditions: list[str] = Field(default_factory=list)
    exceptions: list[str] = Field(default_factory=list)
    effective_period: str | None = None
    evidence_refs: list[str] = Field(default_factory=list)
    interpretation_type: InterpretationType = InterpretationType.EXPLICIT


class InterpretationCandidate(BaseModel):
    model_config = _BASE

    candidate_reference: str
    interpretation: str
    supporting_evidence: list[str] = Field(default_factory=list)
    relevant_conditions: list[str] = Field(default_factory=list)
    practical_consequences: str = ""


class InvestigationRequest(BaseModel):
    model_config = _BASE

    related_rule_ids: list[str] = Field(default_factory=list)
    related_criterion_ids: list[str] = Field(default_factory=list)
    related_finding_references: list[str] = Field(default_factory=list)
    unresolved_question: str
    reason: str
    information_required: str
    expected_source: InvestigationSource
    expected_contribution: str = ""


class RoutingDecision(BaseModel):
    model_config = _BASE

    action: RoutingAction
    reason_codes: list[str] = Field(default_factory=list)
    targeted_criterion_ids: list[str] = Field(default_factory=list)
    targeted_finding_ids: list[str] = Field(default_factory=list)
    required_tool_requests: list[str] = Field(default_factory=list)
    repair_history: list[str] = Field(default_factory=list)
    remaining_unresolved_issues: list[str] = Field(default_factory=list)


class EscalationDecision(BaseModel):
    model_config = _BASE

    required: bool
    related_policy_ids: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)
    related_finding_ids: list[str] = Field(default_factory=list)
    related_criterion_ids: list[str] = Field(default_factory=list)
    information_required: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    materiality_basis: str = ""


class AnalysisFingerprint(BaseModel):
    model_config = _BASE

    fingerprint: str
    pdf_hash: str
    normalized_document_hash: str
    rulebook_hash: str
    policy_hash: str
    review_date: str | None = None
    parser_id: str
    model_provider: str
    model_id: str
    schema_hash: str
    prompt_hash: str
    tool_hash: str
    validation_id: str


# Names in the architecture brief, mapped onto the models above.
ContractDocument = Document
ExtractedPage = Page
EvidenceCitation = Evidence
RuleApplicability = RuleAssignment
AnalysisReport = ContractReport


def finding_payload_equal(left: Finding, right: Finding) -> bool:
    """Return True when two findings represent the same revision payload."""
    return left.model_dump(mode="json") == right.model_dump(mode="json")

