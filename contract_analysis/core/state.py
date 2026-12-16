"""LangGraph checkpoint-compatible analysis state."""

from __future__ import annotations

import enum
from typing import Annotated, Any, TypedDict
from uuid import uuid4

from pydantic import BaseModel

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisPlan,
    AnalysisTask,
    ChunkTag,
    ClauseChunk,
    CompanyPolicy,
    ContractClassification,
    ContractReport,
    Document,
    ExecutionBudget,
    FindingRecord,
    HumanDecision,
    HumanReviewItem,
    ReviewRule,
    RuleAssignment,
    ValidationIssue,
    VerificationResult,
)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from contract_analysis.core.reducers import (
    append_unique,
    merge_budget,
    merge_chunk_tags,
    merge_findings,
    merge_human_decisions,
    merge_human_review_items,
    merge_rule_assignments,
    merge_task_outcomes,
    merge_validation_issues,
    merge_verification_results,
    replace_value,
    union_sorted,
)


class AnalysisState(TypedDict, total=False):
    """Shared graph state (serializable values only)."""

    analysis_id: str
    document: Document
    clause_chunks: list[ClauseChunk]
    classification: ContractClassification
    review_rules: list[ReviewRule]
    company_policies: list[CompanyPolicy] | None
    rule_assignments: Annotated[dict[str, RuleAssignment], merge_rule_assignments]
    chunk_tags: Annotated[dict[str, ChunkTag], merge_chunk_tags]
    plan: AnalysisPlan
    pending_tasks: list[AnalysisTask]
    completed_task_ids: Annotated[list[str], union_sorted]
    findings: Annotated[dict[str, FindingRecord], merge_findings]
    validation_issues: Annotated[dict[str, ValidationIssue], merge_validation_issues]
    verification_results: Annotated[
        dict[str, VerificationResult], merge_verification_results
    ]
    human_review_items: Annotated[
        dict[str, HumanReviewItem], merge_human_review_items
    ]
    human_decisions: Annotated[dict[str, HumanDecision], merge_human_decisions]
    execution_budget: Annotated[ExecutionBudget, merge_budget]
    iteration: Annotated[int, replace_value]
    final_report: ContractReport
    errors: Annotated[list[str], append_unique]
    dispatch_batch_task_ids: Annotated[list[str], replace_value]
    task_outcomes: Annotated[dict[str, str], merge_task_outcomes]
    investigation_complete: Annotated[bool, replace_value]
    plan_correction_attempts: Annotated[int, replace_value]
    plan_validation_replan: Annotated[bool, replace_value]
    ingestion_failed: Annotated[bool, replace_value]
    awaiting_human_review: Annotated[bool, replace_value]
    # Trace correlation (analysis/thread/root trace ids, human-review request time).
    # Plain JSON-safe dict so a resumed process can link a continuation trace.
    observability_context: Annotated[dict[str, Any], replace_value]


def new_analysis_id(document_id: str) -> str:
    """Create a stable analysis session id for a document run."""
    return stable_id("analysis", document_id, uuid4().hex)


def initial_execution_budget() -> ExecutionBudget:
    return ExecutionBudget()


def initial_state(
    document: Document,
    *,
    analysis_id: str | None = None,
    review_rules: list[ReviewRule] | None = None,
    company_policies: list[CompanyPolicy] | None = None,
    limits: ExecutionLimits | None = None,
) -> AnalysisState:
    """
    Build a fresh analysis state after PDF parse (before planning).

    ``limits`` is accepted for API symmetry with runtime; limits are enforced
    by the runtime module, not stored in checkpointed state.
    """
    _ = limits
    aid = analysis_id or new_analysis_id(document.document_id)
    state: AnalysisState = {
        "analysis_id": aid,
        "document": document,
        "clause_chunks": [],
        "review_rules": review_rules or [],
        "company_policies": company_policies,
        "rule_assignments": {},
        "chunk_tags": {},
        "pending_tasks": [],
        "completed_task_ids": [],
        "findings": {},
        "validation_issues": {},
        "verification_results": {},
        "human_review_items": {},
        "human_decisions": {},
        "execution_budget": initial_execution_budget(),
        "iteration": 0,
        "errors": [],
        "dispatch_batch_task_ids": [],
        "task_outcomes": {},
        "investigation_complete": False,
        "plan_correction_attempts": 0,
        "plan_validation_replan": False,
        "ingestion_failed": False,
        "awaiting_human_review": False,
    }
    return state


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