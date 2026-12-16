"""Explicit termination reason constants for execution budget."""

from __future__ import annotations


class TerminationReason:
    ALL_CRITERIA_EVALUATED = "all_criteria_evaluated"
    REPLANNING_LIMIT_EXHAUSTED = "replanning_limit_exhausted"
    VERIFICATION_LIMIT_EXHAUSTED = "verification_limit_exhausted"
    RETRIEVAL_BUDGET_EXHAUSTED = "retrieval_budget_exhausted"
    LLM_BUDGET_EXHAUSTED = "llm_budget_exhausted"
    TOKEN_BUDGET_EXHAUSTED = "token_budget_exhausted"
    ACTIVE_TIME_EXHAUSTED = "active_time_exhausted"
    NO_PROGRESS_THRESHOLD = "no_progress_threshold_reached"
    HUMAN_JUDGMENT_REQUIRED = "human_judgment_required"
    CRITICAL_FAILURE = "critical_unrecoverable_failure"
    PLANNING_LIMIT_EXHAUSTED = "planning_limit_exhausted"