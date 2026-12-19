"""LangGraph checkpoint-compatible review state."""

from __future__ import annotations

import enum
from typing import Annotated, Any, TypedDict
from uuid import uuid4

from pydantic import BaseModel

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    ARCHITECTURE_VERSION,
    AnalysisPhase,
    AnalysisRunStatus,
    CompanyPolicy,
    AnalysisFingerprint,
    ContractClassification,
    ContractReport,
    ConversationMessage,
    CriterionAssessment,
    CriterionCoverageEntry,
    Document,
    EscalationDecision,
    ExecutionMetrics,
    ExtractedFact,
    FindingRecord,
    HumanDecision,
    HumanReviewItem,
    InvestigationRequest,
    ReviewRule,
    RoutingDecision,
    RuleAssignment,
    RuleOutcome,
    ToolCall,
    ToolResult,
    ValidationIssue,
    VerificationResult,
    VerifiedEvidence,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from contract_analysis.core.reducers import (
    append_unique,
    merge_findings,
    merge_human_decisions,
    merge_human_review_items,
    merge_criterion_assessments,
    merge_criterion_coverage,
    merge_rule_assignments,
    merge_rule_outcomes,
    merge_tool_results,
    merge_validation_issues,
    merge_verification_results,
    merge_verified_evidence,
    replace_value,
)


def new_analysis_id(document_id: str) -> str:
    """Create a stable analysis session id for a document run."""
    return stable_id("analysis", document_id, uuid4().hex)


def build_checkpoint_serializer() -> JsonPlusSerializer:
    """
    LangGraph checkpoint serializer with msgpack allowlist for core Pydantic types.

    Runtime checkpoint initialization should use this serializer (or equivalent
    allowlist) so analysis state round-trips without strict-mode deserialization
    failures.
    """
    import contract_analysis.core.models as models

    allowed: list[type] = []
    for name in dir(models):
        obj = getattr(models, name)
        if not isinstance(obj, type):
            continue
        if issubclass(obj, BaseModel):
            allowed.append(obj)
        elif issubclass(obj, enum.StrEnum):
            allowed.append(obj)
    # Default JsonPlusSerializer uses allowed_msgpack_modules=True (warn on every
    # custom type). Start from an explicit allowlist so with_msgpack_allowlist merges.
    return JsonPlusSerializer(allowed_msgpack_modules=()).with_msgpack_allowlist(allowed)


class ReviewState(TypedDict, total=False):
    """
    Checkpoint state for the single-reviewer graph.

    One writer updates each field. Findings, decisions, applicability, outcomes,
    validation issues, verification results, and tool results merge by stable id
    so a replayed node replaces the same record instead of appending a duplicate.
    Messages, pending tool calls, and phase are last-write: the node that owns
    them returns the full value. Do not append messages inside a node that may
    run twice after an interrupt.
    """

    analysis_id: str
    architecture_version: str
    document: Document
    rulebook_version: str
    company_policies: list[CompanyPolicy] | None
    classification: ContractClassification | None
    contracting_parties: list[str]
    review_rules: list[ReviewRule]
    rule_applicability: Annotated[dict[str, RuleAssignment], merge_rule_assignments]
    rule_outcomes: Annotated[dict[str, RuleOutcome], merge_rule_outcomes]
    messages: Annotated[list[ConversationMessage], replace_value]
    pending_tool_calls: Annotated[list[ToolCall], replace_value]
    tool_results: Annotated[dict[str, ToolResult], merge_tool_results]
    findings: Annotated[dict[str, FindingRecord], merge_findings]
    validation_issues: Annotated[dict[str, ValidationIssue], merge_validation_issues]
    verification_results: Annotated[
        dict[str, VerificationResult], merge_verification_results
    ]
    human_review_items: Annotated[
        dict[str, HumanReviewItem], merge_human_review_items
    ]
    human_decisions: Annotated[dict[str, HumanDecision], merge_human_decisions]
    execution_metrics: Annotated[ExecutionMetrics, replace_value]
    phase: Annotated[AnalysisPhase, replace_value]
    run_status: Annotated[AnalysisRunStatus, replace_value]
    validation_feedback: Annotated[str, replace_value]
    final_report: ContractReport | None
    errors: Annotated[list[str], append_unique]
    observability_context: Annotated[dict[str, Any], replace_value]
    recursion_limit: Annotated[int, replace_value]
    analysis_fingerprint: str
    effective_model_config: dict[str, Any]
    criterion_assessments: Annotated[dict[str, CriterionAssessment], merge_criterion_assessments]
    criterion_coverage: Annotated[dict[str, CriterionCoverageEntry], merge_criterion_coverage]
    extracted_facts: list[ExtractedFact]
    verified_evidence: Annotated[dict[str, VerifiedEvidence], merge_verified_evidence]
    investigation_requests: list[InvestigationRequest]
    routing_decision: RoutingDecision | None
    escalation_decision: EscalationDecision | None
    repair_history: list[str]
    autonomous_model_calls: int
    targeted_rounds: int
    open_ended_review_status: str
    cache_status: str
    force_fresh: bool


def initial_review_state(
    document: Document,
    *,
    analysis_id: str | None = None,
    review_rules: list[ReviewRule] | None = None,
    company_policies: list[CompanyPolicy] | None = None,
    rulebook_version: str = "general-27",
    recursion_limit: int = 50,
) -> ReviewState:
    """State after a successful parse, before initialize_review."""
    return {
        "analysis_id": analysis_id or new_analysis_id(document.document_id),
        "architecture_version": ARCHITECTURE_VERSION,
        "document": document,
        "rulebook_version": rulebook_version,
        "company_policies": company_policies,
        "classification": None,
        "contracting_parties": [],
        "review_rules": review_rules or [],
        "rule_applicability": {},
        "rule_outcomes": {},
        "messages": [],
        "pending_tool_calls": [],
        "tool_results": {},
        "findings": {},
        "validation_issues": {},
        "verification_results": {},
        "human_review_items": {},
        "human_decisions": {},
        "execution_metrics": ExecutionMetrics(recursion_limit=recursion_limit),
        "phase": AnalysisPhase.PARSE_DOCUMENT,
        "run_status": AnalysisRunStatus.IN_PROGRESS,
        "validation_feedback": "",
        "final_report": None,
        "errors": [],
        "observability_context": {},
        "recursion_limit": recursion_limit,
        "analysis_fingerprint": "",
        "effective_model_config": {},
        "criterion_assessments": {},
        "criterion_coverage": {},
        "extracted_facts": [],
        "verified_evidence": {},
        "investigation_requests": [],
        "routing_decision": None,
        "escalation_decision": None,
        "repair_history": [],
        "autonomous_model_calls": 0,
        "targeted_rounds": 0,
        "open_ended_review_status": "",
        "cache_status": "fresh",
        "force_fresh": False,
    }
