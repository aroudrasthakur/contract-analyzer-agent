"""Runtime-level errors."""

from __future__ import annotations

from contract_analysis.retrieval.runtime_protocol import BudgetExhaustedError


class ActiveTimeExhaustedError(BudgetExhaustedError):
    """Raised when active processing time is exhausted."""


class LLMConfigurationError(RuntimeError):
    """Non-retryable LLM setup or authentication failure."""


class AnalysisTerminatedError(RuntimeError):
    """Raised when analysis has been terminated and should not continue."""