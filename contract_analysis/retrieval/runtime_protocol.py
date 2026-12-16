"""Protocol implemented by ``contract_analysis.runtime`` for retrieval guardrails."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class BudgetExhaustedError(RuntimeError):
    """Raised when retrieval budget limits are exceeded."""


@runtime_checkable
class RetrievalRuntime(Protocol):
    """
    Narrow runtime surface used by retrieval.

    The integration ``Runtime`` class should implement this protocol.
    """

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_id: str | None = None,
    ) -> list[list[float]]:
        """Return one embedding vector per input string (same order)."""

    def reserve_retrieval_call(self, task_id: str) -> None:
        """
        Account one retrieval call toward per-task and global limits.

        Raises ``BudgetExhaustedError`` when a limit would be exceeded.
        Cache hits must still invoke this before returning cached results.
        """