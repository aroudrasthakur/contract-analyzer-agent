"""Explicit conditional routing for the single-reviewer graph."""

from __future__ import annotations

from typing import Literal

from contract_analysis.core.models import AnalysisRunStatus, DecisionType, IssueType
from contract_analysis.core.state import ReviewState
from contract_analysis.human_review.prepare import pending_review_items

CORRECTABLE_ISSUE_TYPES = frozenset(
    {
        IssueType.INVALID_CITATION,
        IssueType.MISSING_RULE_EVALUATION,
        IssueType.INVALID_APPLICABILITY,
        IssueType.INCOMPLETE_ANALYSIS,
        IssueType.UNSUPPORTED_CONCLUSION,
        IssueType.OVERLOOKED_EXCEPTION,
        IssueType.CONTRADICTION,
        IssueType.MISSING_CHUNK_COVERAGE,
        IssueType.INCONSISTENT_FINDING_CLASSIFICATION,
        IssueType.INCONSISTENT_RULE_OUTCOME,
    }
)

HUMAN_ISSUE_TYPES = frozenset(
    {
        IssueType.AMBIGUITY,
        IssueType.UNSUPPORTED_INPUT,
        IssueType.EXTRACTION_FAILURE,
    }
)


def _ctx(state: ReviewState) -> dict:
    value = state.get("observability_context") or {}
    return value if isinstance(value, dict) else {}


def _failed(state: ReviewState) -> bool:
    return state.get("run_status") == AnalysisRunStatus.FAILED


def route_after_parse(
    state: ReviewState,
) -> Literal["initialize_review", "generate_report"]:
    if _failed(state) or state.get("document") is None:
        return "generate_report"
    if _ctx(state).get("ingestion_failed"):
        return "generate_report"
    return "initialize_review"


def route_after_initialize(
    state: ReviewState,
) -> Literal["review_agent", "generate_report"]:
    if _failed(state) or _ctx(state).get("unsupported_input"):
        return "generate_report"
    return "review_agent"


def route_after_review_agent(
    state: ReviewState,
) -> Literal["execute_tools", "validate_review", "review_agent", "generate_report"]:
    if _failed(state) or state.get("run_status") == AnalysisRunStatus.INCOMPLETE:
        return "generate_report"
    if state.get("pending_tool_calls"):
        return "execute_tools"
    kind = str(_ctx(state).get("last_review_kind") or "")
    if kind == "parse_error":
        return "review_agent"
    if kind == "model_error":
        return "generate_report"
    return "validate_review"


def route_after_validate(
    state: ReviewState,
) -> Literal["review_agent", "prepare_human_review", "generate_report"]:
    if _failed(state) or state.get("run_status") == AnalysisRunStatus.INCOMPLETE:
        return "generate_report"
    stored = str(_ctx(state).get("validate_route") or "")
    if stored in {"review_agent", "prepare_human_review", "generate_report"}:
        return stored  # type: ignore[return-value]
    issues = [
        issue
        for issue in (state.get("validation_issues") or {}).values()
        if not str(issue.explanation).startswith("Resolved:")
    ]
    if any(issue.issue_type in CORRECTABLE_ISSUE_TYPES for issue in issues):
        return "review_agent"
    if pending_review_items(state) or any(
        issue.requires_human_review or issue.issue_type in HUMAN_ISSUE_TYPES
        for issue in issues
    ):
        return "prepare_human_review"
    ctx = _ctx(state)
    investigation_ids = [item for item in (ctx.get("investigation_finding_ids") or []) if item]
    if ctx.get("coverage_gaps") or (
        ctx.get("needs_additional_investigation") and investigation_ids
    ):
        return "review_agent"
    if _ctx(state).get("needs_human_judgment"):
        return "prepare_human_review"
    return "generate_report"


def route_after_prepare(
    state: ReviewState,
) -> Literal["human_review_interrupt", "generate_report"]:
    if pending_review_items(state):
        return "human_review_interrupt"
    return "generate_report"


def route_after_human_decisions(
    state: ReviewState,
) -> Literal["review_agent", "prepare_human_review", "human_review_interrupt", "generate_report"]:
    stored = str(_ctx(state).get("human_route") or "")
    if stored in {
        "review_agent",
        "prepare_human_review",
        "human_review_interrupt",
        "generate_report",
    }:
        return stored  # type: ignore[return-value]
    if _ctx(state).get("invalid_human_decision"):
        return "human_review_interrupt"
    decisions = state.get("human_decisions") or {}
    if any(
        decision.decision_type
        in {DecisionType.ACCEPT_INTERPRETATION, DecisionType.PROVIDE_INTERPRETATION}
        for decision in decisions.values()
    ) and _ctx(state).get("human_requires_reassessment"):
        return "review_agent"
    if pending_review_items(state):
        return "prepare_human_review"
    return "generate_report"
