"""Execute one pending reviewer tool call against checkpointed ReviewState."""

from __future__ import annotations

import json
import time
from typing import Any

from contract_analysis.core.models import Document, ToolCall, ToolResult
from contract_analysis.core.state import ReviewState
from contract_analysis.tools.review import (
    REVIEW_TOOL_NAMES,
    TOOL_CALCULATE,
    TOOL_FIND_EXACT_TEXT,
    TOOL_LOOKUP_PAGE,
    ReviewToolsImpl,
)


def _stringify_operands(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    operands: dict[str, str] = {}
    for key, value in raw.items():
        if value is None:
            continue
        text = str(value).strip()
        if not text:
            continue
        operands[str(key)] = text
    return operands


def _calculator_operands(arguments: dict[str, Any]) -> dict[str, str]:
    if isinstance(arguments.get("operands"), dict):
        return _stringify_operands(arguments["operands"])
    skip = {"operation", "operands"}
    return _stringify_operands({k: v for k, v in arguments.items() if k not in skip})


class ReviewToolExecutor:
    """Workstream D implementation of ToolExecutor for execute_tools."""

    def __init__(
        self,
        tools: ReviewToolsImpl | None = None,
        *,
        instrumentation: Any | None = None,
    ) -> None:
        self._tools = tools or ReviewToolsImpl()
        self._instrumentation = instrumentation

    async def execute(self, call: ToolCall, state: ReviewState) -> ToolResult:
        started = time.perf_counter()
        instrumentation = self._instrumentation
        iteration = None
        metrics = state.get("execution_metrics")
        if metrics is not None:
            iteration = getattr(metrics, "review_iterations", None)

        async def _run() -> ToolResult:
            return self._execute_sync(call, state)

        if instrumentation is None:
            return await _run()

        with instrumentation.tool_execution(
            tool_name=call.name,
            tool_call_id=call.tool_call_id,
            iteration=iteration,
        ) as span:
            result = await _run()
            duration_ms = (time.perf_counter() - started) * 1000
            instrumentation.record_tool_result(
                span,
                status="success" if result.ok else "error",
                error_category=None if result.ok else "tool_error",
                duration_ms=duration_ms,
            )
            return result

    def _execute_sync(self, call: ToolCall, state: ReviewState) -> ToolResult:
        name = (call.name or "").strip()
        if name not in REVIEW_TOOL_NAMES:
            return ToolResult(
                tool_call_id=call.tool_call_id,
                name=call.name,
                ok=False,
                content=json.dumps(
                    {
                        "ok": False,
                        "error": f"unsupported tool: {call.name}",
                        "allowed_tools": sorted(REVIEW_TOOL_NAMES),
                    }
                ),
            )
        document = state.get("document")
        if not isinstance(document, Document):
            return ToolResult(
                tool_call_id=call.tool_call_id,
                name=name,
                ok=False,
                content=json.dumps({"ok": False, "error": "document is missing from state"}),
            )
        arguments = dict(call.arguments or {})
        try:
            if name == TOOL_CALCULATE:
                operation = str(arguments.get("operation") or "")
                content = self._tools.calculate(operation, _calculator_operands(arguments))
                parsed = json.loads(content)
                ok = not parsed.get("error")
                return ToolResult(
                    tool_call_id=call.tool_call_id,
                    name=name,
                    ok=ok,
                    content=content,
                )
            if name == TOOL_LOOKUP_PAGE:
                page_number = int(arguments.get("page_number"))
                content = self._tools.lookup_page(document, page_number)
                parsed = json.loads(content)
                return ToolResult(
                    tool_call_id=call.tool_call_id,
                    name=name,
                    ok=bool(parsed.get("ok")),
                    content=content,
                )
            query = str(arguments.get("query") or "")
            if not query.strip():
                return ToolResult(
                    tool_call_id=call.tool_call_id,
                    name=name,
                    ok=False,
                    content=json.dumps({"ok": False, "error": "query must be a non-empty string"}),
                )
            matches = self._tools.find_exact_text(document, query)
            content = json.dumps(
                {
                    "ok": True,
                    "query": query,
                    "match_count": len(matches),
                    "matches": [item.model_dump(mode="json") for item in matches],
                }
            )
            return ToolResult(
                tool_call_id=call.tool_call_id,
                name=name,
                ok=True,
                content=content,
            )
        except (TypeError, ValueError, KeyError) as exc:
            return ToolResult(
                tool_call_id=call.tool_call_id,
                name=name,
                ok=False,
                content=json.dumps({"ok": False, "error": str(exc)}),
            )


# Graph-facing alias matching the protocol name.
ToolExecutor = ReviewToolExecutor
