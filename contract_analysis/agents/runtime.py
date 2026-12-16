"""Runtime protocol consumed by specialist and verification agents."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from contract_analysis.core.config import ExecutionLimits, Settings
from contract_analysis.core.models import (
    ClauseChunk,
    ExecutionBudget,
    FinancialAmount,
    RankedChunk,
    SearchFilters,
)


class LLMToolCall(BaseModel):
    """Normalized tool invocation from an LLM response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    args: dict[str, Any]


class LLMResponse(BaseModel):
    """Normalized LLM chat completion."""

    model_config = ConfigDict(extra="forbid")

    content: str | None = None
    tool_calls: list[LLMToolCall] = []


@runtime_checkable
class AgentRuntime(Protocol):
    """Instrumented runtime surface required by agent modules."""

    @property
    def settings(self) -> Settings: ...

    @property
    def limits(self) -> ExecutionLimits: ...

    @property
    def execution_budget(self) -> ExecutionBudget: ...

    def budget_summary(self) -> str: ...

    def can_invoke_llm(self) -> bool: ...

    def can_retrieve(self, task_id: str) -> bool: ...

    def max_tool_loop_iterations(self) -> int: ...

    async def invoke_llm(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        task_id: str | None = None,
    ) -> LLMResponse: ...

    async def invoke_structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[BaseModel],
        *,
        task_id: str | None = None,
    ) -> BaseModel: ...

    async def hybrid_search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]: ...

    async def semantic_search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]: ...

    async def keyword_search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]: ...

    async def lookup_clause(self, section_id: str, task_id: str) -> list[ClauseChunk]: ...

    async def get_chunk(self, chunk_id: str, task_id: str) -> ClauseChunk | None: ...

    def calculator(
        self,
        operation: str,
        operands: dict[str, Any],
    ) -> dict[str, Any]: ...