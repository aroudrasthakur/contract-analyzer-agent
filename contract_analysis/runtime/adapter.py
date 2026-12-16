"""Adapters exposing ``Runtime`` as agent and planning runtime protocols."""

from __future__ import annotations

from typing import Any, TypeVar

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from contract_analysis.agents.runtime import AgentRuntime, LLMResponse, LLMToolCall
from contract_analysis.core.config import ExecutionLimits
from contract_analysis.core.models import (
    ClauseChunk,
    ExecutionBudget,
    RankedChunk,
    SearchFilters,
)
from contract_analysis.planning.runtime import PlanningRuntime
from contract_analysis.retrieval.service import RetrievalService, SearchMode
from contract_analysis.runtime.budget import PLANNING_TASK_ID, VERIFICATION_TASK_ID
from contract_analysis.runtime.context import Runtime
from contract_analysis.runtime.errors import BudgetExhaustedError

T = TypeVar("T", bound=BaseModel)


class _ServiceBackend:
    """Bridge ``RetrievalService`` modes to the retrieval gateway."""

    def __init__(self, service: RetrievalService) -> None:
        self._service = service

    async def search(
        self,
        query: str,
        *,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]:
        return await self._service.search(query, top_k, filters, task_id)

    async def lookup_clause(
        self,
        section_id: str,
        *,
        task_id: str,
    ) -> list[ClauseChunk]:
        return await self._service.lookup_clause(section_id, task_id)

    async def get_chunk(self, chunk_id: str, *, task_id: str) -> ClauseChunk:
        return await self._service.get_chunk(chunk_id, task_id)


class RuntimeAdapter(AgentRuntime, PlanningRuntime):
    """Unified instrumented surface for planning, specialists, and verification."""

    def __init__(self, runtime: Runtime, retrieval: RetrievalService | None = None) -> None:
        self._runtime = runtime
        self._retrieval = retrieval
        self.session: Any | None = None
    def set_retrieval(self, retrieval: RetrievalService) -> None:
        self._retrieval = retrieval

    @property
    def runtime(self) -> Runtime:
        return self._runtime

    @property
    def settings(self):
        return self._runtime.settings

    @property
    def limits(self) -> ExecutionLimits:
        return self._runtime.settings.execution_limits

    @property
    def execution_budget(self) -> ExecutionBudget:
        return self._runtime.budget.snapshot()

    def budget_summary(self) -> str:
        budget = self.execution_budget
        limits = self.limits
        return (
            f"llm_calls={budget.llm_calls}/{limits.max_llm_calls}; "
            f"tokens={budget.input_tokens + budget.output_tokens + budget.reserved_tokens}"
            f"/{limits.max_total_tokens}; "
            f"retrieval={budget.total_retrieval_calls}/{limits.max_total_retrieval_calls}; "
            f"active_seconds={budget.active_processing_seconds:.1f}/"
            f"{limits.max_active_processing_seconds}"
        )

    def can_invoke_llm(self) -> bool:
        try:
            self._runtime.budget.assert_not_terminated()
            budget = self.execution_budget
            if budget.llm_calls >= self.limits.max_llm_calls:
                return False
            used = budget.input_tokens + budget.output_tokens + budget.reserved_tokens
            return used < self.limits.max_total_tokens
        except Exception:
            return False

    def can_retrieve(self, task_id: str) -> bool:
        try:
            self._runtime.budget.assert_not_terminated()
            budget = self.execution_budget
            if budget.total_retrieval_calls >= self.limits.max_total_retrieval_calls:
                return False
            per_task = budget.retrieval_calls_by_task.get(task_id, 0)
            return per_task < self.limits.max_retrieval_calls_per_task
        except Exception:
            return False

    def max_tool_loop_iterations(self) -> int:
        return 8

    def planning_budget_available(self) -> bool:
        if not self.can_invoke_llm():
            return False
        budget = self.execution_budget
        limits = self.limits
        if budget.planning_rounds < limits.initial_planning_rounds:
            return True
        return budget.replanning_rounds < limits.max_replanning_rounds

    async def structured_llm(
        self,
        *,
        operation: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        if "replan" in operation:
            self._runtime.budget.consume_replanning_round()
        else:
            self._runtime.budget.consume_planning_round()
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        result = await self._runtime.llm.invoke_structured(
            messages,
            response_model,
            task_id=PLANNING_TASK_ID,
            agent_role="PLANNING",
            iteration=None,
        )
        if not isinstance(result, response_model):
            return response_model.model_validate(result)
        return result

    async def invoke_llm(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
        task_id: str | None = None,
    ) -> LLMResponse:
        lc_messages = _to_lc_messages(messages)
        bound_tools = tools or None
        response = await self._runtime.llm.invoke_chat(
            lc_messages,
            task_id=task_id,
            agent_role=None,
            tools=_lc_tools(bound_tools) if bound_tools else None,
            iteration=None,
        )
        return _from_ai_message(response)

    async def invoke_structured(
        self,
        messages: list[dict[str, Any]],
        schema: type[BaseModel],
        *,
        task_id: str | None = None,
    ) -> BaseModel:
        lc_messages = _to_lc_messages(messages)
        return await self._runtime.llm.invoke_structured(
            lc_messages,
            schema,
            task_id=task_id or VERIFICATION_TASK_ID,
            agent_role=None,
            iteration=None,
        )

    async def hybrid_search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]:
        return await self._search(query, top_k, filters, task_id, mode="hybrid")

    async def semantic_search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]:
        return await self._search(query, top_k, filters, task_id, mode="semantic")

    async def keyword_search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
    ) -> list[RankedChunk]:
        return await self._search(query, top_k, filters, task_id, mode="keyword")

    async def _search(
        self,
        query: str,
        top_k: int,
        filters: SearchFilters | None,
        task_id: str,
        *,
        mode: SearchMode,
    ) -> list[RankedChunk]:
        if self._retrieval is None:
            raise RuntimeError("retrieval service not initialized")
        previous = self._retrieval.mode
        self._retrieval.mode = mode
        try:
            return await self._retrieval.search(query, top_k, filters, task_id)
        except BudgetExhaustedError:
            raise
        finally:
            self._retrieval.mode = previous

    async def lookup_clause(self, section_id: str, task_id: str) -> list[ClauseChunk]:
        if self._retrieval is None:
            return []
        return await self._retrieval.lookup_clause(section_id, task_id)

    async def get_chunk(self, chunk_id: str, task_id: str) -> ClauseChunk | None:
        if self._retrieval is None:
            return None
        try:
            return await self._retrieval.get_chunk(chunk_id, task_id)
        except KeyError:
            return None

    def calculator(self, operation: str, operands: dict[str, Any]) -> dict[str, Any]:
        result = self._runtime.calculator.compute(operation, operands)
        return result.model_dump(mode="json")


def _to_lc_messages(messages: list[dict[str, Any]]) -> list[Any]:
    converted: list[Any] = []
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role == "system":
            converted.append(SystemMessage(content=str(content)))
        elif role == "assistant":
            converted.append(AIMessage(content=str(content)))
        else:
            converted.append(HumanMessage(content=str(content)))
    return converted


def _lc_tools(tool_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": schema["name"],
                "description": schema.get("description", ""),
                "parameters": schema.get("parameters", {}),
            },
        }
        for schema in tool_schemas
    ]


def _from_ai_message(message: Any) -> LLMResponse:
    tool_calls: list[LLMToolCall] = []
    raw_tools = getattr(message, "tool_calls", None) or []
    for idx, call in enumerate(raw_tools):
        if isinstance(call, dict):
            name = call.get("name") or call.get("function", {}).get("name", "")
            args = call.get("args") or call.get("arguments") or {}
            call_id = call.get("id") or f"call_{idx}"
        else:
            name = getattr(call, "name", "")
            args = getattr(call, "args", {})
            call_id = getattr(call, "id", f"call_{idx}")
        if isinstance(args, str):
            import json

            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        tool_calls.append(LLMToolCall(id=str(call_id), name=str(name), args=dict(args)))
    content = getattr(message, "content", None)
    if isinstance(content, list):
        text = " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    else:
        text = str(content) if content is not None else None
    return LLMResponse(content=text, tool_calls=tool_calls)