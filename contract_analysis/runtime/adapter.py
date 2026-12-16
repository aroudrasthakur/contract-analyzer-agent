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
from contract_analysis.observability import retrieval as retrieval_trace
from contract_analysis.observability.errors import categorize_error
from contract_analysis.observability.privacy import fingerprint
from contract_analysis.observability.tracer import child_span, current_span
from contract_analysis.planning.runtime import PlanningRuntime
from contract_analysis.retrieval.section_index import canonicalize_section_id
from contract_analysis.retrieval.service import RetrievalService, SearchMode
from contract_analysis.runtime.budget import PLANNING_TASK_ID, VERIFICATION_TASK_ID
from contract_analysis.runtime.context import Runtime

T = TypeVar("T", bound=BaseModel)

_SEARCH_METHODS: dict[str, str] = {
    "hybrid": retrieval_trace.HYBRID_SEARCH,
    "semantic": retrieval_trace.SEMANTIC_SEARCH,
    "keyword": retrieval_trace.KEYWORD_SEARCH,
}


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
        self._cross_reference_keys: set[str] | None = None
        self._llm_block_reported: set[str] = set()

    def set_retrieval(self, retrieval: RetrievalService) -> None:
        self._retrieval = retrieval
        self._cross_reference_keys = None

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
        allowed, reason = self._llm_precheck()
        if not allowed:
            self._report_llm_block(reason)
        return allowed

    def _llm_precheck(self) -> tuple[bool, str]:
        try:
            self._runtime.budget.assert_not_terminated()
            budget = self.execution_budget
            if budget.llm_calls >= self.limits.max_llm_calls:
                return False, "llm_call_limit"
            used = budget.input_tokens + budget.output_tokens + budget.reserved_tokens
            if used >= self.limits.max_total_tokens:
                return False, "token_budget"
            return True, ""
        except Exception:
            return False, "analysis_terminated"

    def _report_llm_block(self, reason: str) -> None:
        span = current_span()
        key = span.span_id if span is not None else "none"
        if key in self._llm_block_reported:
            return
        self._llm_block_reported.add(key)
        self._runtime.tracer.guardrail_event(
            "llm_precheck",
            {
                "reason": reason,
                "termination_reason": self._runtime.budget.termination_reason(),
            },
        )

    def can_retrieve(self, task_id: str) -> bool:
        try:
            self._runtime.budget.assert_not_terminated()
            budget = self.execution_budget
            if budget.total_retrieval_calls >= self.limits.max_total_retrieval_calls:
                reason = "retrieval_total_limit"
            elif budget.retrieval_calls_by_task.get(task_id, 0) >= (
                self.limits.max_retrieval_calls_per_task
            ):
                reason = "retrieval_per_task_limit"
            else:
                return True
        except Exception:
            reason = "analysis_terminated"
        self._runtime.tracer.guardrail_event(
            "retrieval_precheck", {"reason": reason, "task_id": task_id}
        )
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
        span = current_span()
        request_kind = (
            "repair"
            if span is not None and span.metadata.get("planning_mode") == "plan_correction"
            else "initial"
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        max_output = int(self.limits.planning_max_output_tokens)
        result = await self._runtime.llm.invoke_structured(
            messages,
            response_model,
            task_id=PLANNING_TASK_ID,
            agent_role="PLANNING",
            iteration=None,
            max_output_tokens=max_output,
            request_kind=request_kind,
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
        method = _SEARCH_METHODS.get(mode, mode)
        cache_hit = self._search_cache_hit(query, top_k, filters, mode)
        with retrieval_trace.retrieval_span(
            method=method,
            task_id=task_id,
            top_k=top_k,
            query=query,
            filters=filters,
            cache_hit=cache_hit,
        ) as trace:
            previous = self._retrieval.mode
            self._retrieval.mode = mode
            try:
                result = await self._retrieval.search(query, top_k, filters, task_id)
            except Exception as exc:
                self._log_retrieval(method, task_id, query, trace, cache_hit, exc=exc)
                raise
            finally:
                self._retrieval.mode = previous
            trace.record_result(result, remaining_budget=self._remaining_retrieval(task_id))
            self._log_retrieval(method, task_id, query, trace, cache_hit)
            return result

    async def lookup_clause(self, section_id: str, task_id: str) -> list[ClauseChunk]:
        if self._retrieval is None:
            return []
        method = (
            retrieval_trace.CROSS_REFERENCE_LOOKUP
            if self._is_cross_reference(section_id)
            else retrieval_trace.CLAUSE_LOOKUP
        )
        with retrieval_trace.retrieval_span(
            method=method, task_id=task_id, identifier=section_id
        ) as trace:
            try:
                result = await self._retrieval.lookup_clause(section_id, task_id)
            except Exception as exc:
                self._log_retrieval(method, task_id, section_id, trace, None, exc=exc)
                raise
            trace.record_result(result, remaining_budget=self._remaining_retrieval(task_id))
            self._log_retrieval(method, task_id, section_id, trace, None)
            return result

    async def get_chunk(self, chunk_id: str, task_id: str) -> ClauseChunk | None:
        if self._retrieval is None:
            return None
        method = retrieval_trace.CHUNK_LOOKUP
        with retrieval_trace.retrieval_span(
            method=method, task_id=task_id, identifier=chunk_id
        ) as trace:
            try:
                result = await self._retrieval.get_chunk(chunk_id, task_id)
            except KeyError as exc:
                trace.span.add_metadata({"chunk_found": False})
                trace.record_result([], remaining_budget=self._remaining_retrieval(task_id))
                self._log_retrieval(method, task_id, chunk_id, trace, None, exc=exc)
                return None
            except Exception as exc:
                self._log_retrieval(method, task_id, chunk_id, trace, None, exc=exc)
                raise
            trace.record_result(result, remaining_budget=self._remaining_retrieval(task_id))
            self._log_retrieval(method, task_id, chunk_id, trace, None)
            return result

    def calculator(self, operation: str, operands: dict[str, Any]) -> dict[str, Any]:
        inputs: dict[str, Any] = {"operation": operation, "operands": operands}
        with child_span(
            "Calculator",
            run_type="tool",
            inputs=inputs,
            metadata={"tool": "calculator", "calculator_operation": operation},
            tags=["tool", "calculator"],
        ) as span:
            result = self._runtime.calculator.compute(operation, operands)
            payload = result.model_dump(mode="json")
            span.set_outputs({"outcome": "success", "calculation_result": payload})
            return payload

    # ------------------------------------------------------- retrieval tracing
    def _search_cache_hit(
        self, query: str, top_k: int, filters: SearchFilters | None, mode: SearchMode
    ) -> bool | None:
        is_cached = getattr(self._retrieval, "is_cached", None)
        if not callable(is_cached):
            return None
        try:
            return bool(is_cached(query, top_k, filters, mode=mode))
        except Exception:  # noqa: BLE001 - cache probing is observability only
            return None

    def _remaining_retrieval(self, task_id: str) -> dict[str, int]:
        budget = self.execution_budget
        limits = self.limits
        return {
            "total_remaining": max(
                0, limits.max_total_retrieval_calls - budget.total_retrieval_calls
            ),
            "task_remaining": max(
                0,
                limits.max_retrieval_calls_per_task
                - budget.retrieval_calls_by_task.get(task_id, 0),
            ),
        }

    def _is_cross_reference(self, section_id: str) -> bool:
        if self._retrieval is None:
            return False
        if self._cross_reference_keys is None:
            keys: set[str] = set()
            for chunk in self._retrieval.indexes.chunks_by_id.values():
                for ref in chunk.cross_references:
                    keys.update(canonicalize_section_id(ref))
            self._cross_reference_keys = keys
        return bool(self._cross_reference_keys.intersection(canonicalize_section_id(section_id)))

    def _log_retrieval(
        self,
        method: str,
        task_id: str,
        lookup_value: str,
        trace: retrieval_trace.RetrievalTrace,
        cache_hit: bool | None,
        *,
        exc: BaseException | None = None,
    ) -> None:
        metadata: dict[str, Any] = {
            "retrieval_method": method,
            "query_fingerprint": fingerprint(lookup_value),
            "chunk_ids": trace.result_chunk_ids,
            "cache_hit": cache_hit,
            "repeated_request": trace.repeated_request,
        }
        if exc is None:
            self._runtime.logger.emit(
                "retrieval_cache_hit" if cache_hit else "retrieval_completed",
                component="runtime_adapter",
                task_id=task_id,
                status="cache_hit" if cache_hit else "success",
                metadata=metadata,
            )
            return
        self._runtime.logger.emit(
            "retrieval_completed",
            component="runtime_adapter",
            task_id=task_id,
            status="failed",
            error_category=categorize_error(exc),
            metadata=metadata,
        )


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
    """Normalize tool schemas for LangChain bind_tools (flat or OpenAI nested)."""
    bound: list[dict[str, Any]] = []
    for schema in tool_schemas:
        if schema.get("type") == "function" and isinstance(schema.get("function"), dict):
            bound.append(schema)
            continue
        bound.append(
            {
                "type": "function",
                "function": {
                    "name": schema["name"],
                    "description": schema.get("description", ""),
                    "parameters": schema.get("parameters", {}),
                },
            }
        )
    return bound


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