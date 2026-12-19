"""Sanitized error categories (class-name based; never exception messages)."""

from __future__ import annotations

_CATEGORY_BY_CLASS = {
    "AuthenticationError": "authentication",
    "PermissionDeniedError": "authentication",
    "LLMConfigurationError": "configuration",
    "RateLimitError": "rate_limit",
    "APITimeoutError": "timeout",
    "TimeoutError": "timeout",
    "APIConnectionError": "connection",
    "ConnectionError": "connection",
    "BudgetExhaustedError": "budget_exhausted",
    "ActiveTimeExhaustedError": "active_time_exhausted",
    "AnalysisTerminatedError": "analysis_terminated",
    "OutputParserException": "structured_output_validation",
    "ValidationError": "structured_output_validation",
    "CancelledError": "cancelled",
    "KeyError": "missing_key",
    "ValueError": "invalid_value",
    "GraphRecursionError": "graph_recursion",
    "UnsupportedContractError": "unsupported_input",
    "APIError": "provider_error",
    "InternalServerError": "provider_error",
    "BadRequestError": "invalid_request",
    "ConflictError": "provider_error",
    "UnprocessableEntityError": "invalid_request",
}

_INTERRUPT_CLASSES = frozenset({"GraphInterrupt", "NodeInterrupt", "GraphBubbleUp"})


def _class_names(exc: BaseException) -> list[str]:
    return [cls.__name__ for cls in type(exc).__mro__]


def categorize_error(exc: BaseException) -> str:
    """Map an exception to a stable category without exposing its message."""
    for name in _class_names(exc):
        category = _CATEGORY_BY_CLASS.get(name)
        if category is not None:
            return category
    return f"other:{type(exc).__name__}"


def is_structured_output_failure(exc: BaseException) -> bool:
    return categorize_error(exc) == "structured_output_validation"


def is_graph_interrupt(exc: BaseException) -> bool:
    return any(name in _INTERRUPT_CLASSES for name in _class_names(exc))
