"""Planning-facing runtime protocol (implemented by contract_analysis.runtime)."""

from __future__ import annotations

from typing import Protocol, TypeVar

T = TypeVar("T")


class PlanningRuntime(Protocol):
    """Instrumented runtime surface used by the Planning Agent."""

    async def structured_llm(
        self,
        *,
        operation: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Run an instrumented structured LLM call and parse into ``response_model``."""
        ...

    def planning_budget_available(self) -> bool:
        """Return False when planning or replanning cannot consume another LLM round."""
        ...