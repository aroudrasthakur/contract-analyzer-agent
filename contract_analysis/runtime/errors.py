"""Runtime-level errors."""

from __future__ import annotations


class LLMConfigurationError(RuntimeError):
    """Non-retryable LLM setup or authentication failure."""


class GraphRecursionIncompleteError(RuntimeError):
    """LangGraph recursion limit stopped execution; checkpointed state is incomplete."""
