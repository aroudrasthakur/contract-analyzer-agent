"""Bounded LangChain-style tool calling loop."""

from __future__ import annotations

import json
from typing import Any

from contract_analysis.agents.runtime import AgentRuntime, LLMResponse
from contract_analysis.agents.tools import (
    TOOL_CALCULATOR,
    TOOL_GET_CHUNK,
    TOOL_HYBRID_SEARCH,
    TOOL_KEYWORD_SEARCH,
    TOOL_LOOKUP_CLAUSE,
    TOOL_SEMANTIC_SEARCH,
    validate_tool_args,
)
from contract_analysis.core.models import SearchFilters
from contract_analysis.observability.errors import categorize_error
from contract_analysis.observability.tracer import record_tool_rejection


def _append_tool_message(
    messages: list[dict[str, Any]],
    *,
    tool_call_id: str,
    payload: Any,
) -> None:
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": json.dumps(payload, default=str),
        }
    )


async def _execute_tool(
    runtime: AgentRuntime,
    name: str,
    args: dict[str, Any],
    *,
    task_id: str,
) -> dict[str, Any]:
    if name == TOOL_HYBRID_SEARCH:
        filters = _search_filters_from_args(args)
        chunks = await runtime.hybrid_search(
            args["query"],
            args.get("top_k", 5),
            filters,
            task_id,
        )
        return {"results": [c.model_dump(mode="json") for c in chunks]}
    if name == TOOL_SEMANTIC_SEARCH:
        filters = _search_filters_from_args(args)
        chunks = await runtime.semantic_search(
            args["query"],
            args.get("top_k", 5),
            filters,
            task_id,
        )
        return {"results": [c.model_dump(mode="json") for c in chunks]}
    if name == TOOL_KEYWORD_SEARCH:
        filters = _search_filters_from_args(args)
        chunks = await runtime.keyword_search(
            args["query"],
            args.get("top_k", 5),
            filters,
            task_id,
        )
        return {"results": [c.model_dump(mode="json") for c in chunks]}
    if name == TOOL_LOOKUP_CLAUSE:
        chunks = await runtime.lookup_clause(args["section_id"], task_id)
        return {"chunks": [c.model_dump(mode="json") for c in chunks]}
    if name == TOOL_GET_CHUNK:
        chunk = await runtime.get_chunk(args["chunk_id"], task_id)
        if chunk is None:
            return {"error": f"chunk not found: {args['chunk_id']!r}"}
        return {"chunk": chunk.model_dump(mode="json")}
    if name == TOOL_CALCULATOR:
        return runtime.calculator(args["operation"], args["operands"])
    raise ValueError(f"unexpected tool: {name!r}")


def _search_filters_from_args(args: dict[str, Any]) -> SearchFilters | None:
    section_ids = args.get("section_ids") or []
    page_numbers = args.get("page_numbers") or []
    if not section_ids and not page_numbers:
        return None
    return SearchFilters(section_ids=list(section_ids), page_numbers=list(page_numbers))


def _assistant_message_from_response(response: LLMResponse) -> dict[str, Any]:
    tool_calls = [
        {
            "id": tc.id,
            "type": "function",
            "function": {"name": tc.name, "arguments": json.dumps(tc.args)},
        }
        for tc in response.tool_calls
    ]
    message: dict[str, Any] = {
        "role": "assistant",
        "content": response.content or "",
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


async def run_tool_loop(
    runtime: AgentRuntime,
    messages: list[dict[str, Any]],
    *,
    allowed_tools: frozenset[str],
    tool_schemas: list[dict[str, Any]],
    task_id: str,
) -> list[dict[str, Any]]:
    """
    Invoke the LLM with tools until it stops proposing tools or limits are hit.
    Mutates and returns ``messages``.
    """
    iterations = 0
    max_iterations = runtime.max_tool_loop_iterations()
    while iterations < max_iterations and runtime.can_invoke_llm():
        response = await runtime.invoke_llm(
            messages,
            tools=tool_schemas,
            temperature=0.0,
            task_id=task_id,
        )
        iterations += 1
        messages.append(_assistant_message_from_response(response))
        if not response.tool_calls:
            break
        for tool_call in response.tool_calls:
            name = tool_call.name
            if name not in allowed_tools:
                record_tool_rejection(name, "not_permitted_for_role", task_id=task_id)
                _append_tool_message(
                    messages,
                    tool_call_id=tool_call.id,
                    payload={
                        "error": (
                            f"Tool {name!r} is not permitted for this agent role."
                        ),
                    },
                )
                continue
            try:
                validate_tool_args(name, tool_call.args)
            except ValueError as exc:
                record_tool_rejection(name, "invalid_arguments", task_id=task_id)
                _append_tool_message(
                    messages,
                    tool_call_id=tool_call.id,
                    payload={"error": str(exc)},
                )
                continue
            if name != TOOL_CALCULATOR and not runtime.can_retrieve(task_id):
                record_tool_rejection(name, "retrieval_budget_exhausted", task_id=task_id)
                _append_tool_message(
                    messages,
                    tool_call_id=tool_call.id,
                    payload={
                        "error": "Retrieval budget exhausted for this task or contract.",
                    },
                )
                continue
            try:
                result = await _execute_tool(
                    runtime,
                    name,
                    tool_call.args,
                    task_id=task_id,
                )
            except Exception as exc:  # noqa: BLE001 — surface tool failures to the model
                record_tool_rejection(
                    name, "tool_execution_failed", task_id=task_id,
                    error_category=categorize_error(exc),
                )
                result = {"error": str(exc)}
            _append_tool_message(
                messages,
                tool_call_id=tool_call.id,
                payload=result,
            )
    return messages