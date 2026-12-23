"""Direct OpenAI SDK invocation for the single review agent."""

from __future__ import annotations

import contextlib
import json
import time
from datetime import datetime, timezone
from typing import Any

from openai import AsyncOpenAI, AuthenticationError

from contract_analysis.agents.review_schema import (
    openai_review_response_format,
    openai_review_text_format,
)
from contract_analysis.core.config import Settings
from contract_analysis.core.models import ConversationMessage, ReviewTurn, ToolCall
from contract_analysis.observability.cost import COST_SOURCE, estimate_cost_usd, price_assumptions
from contract_analysis.observability.errors import categorize_error
from contract_analysis.observability.snapshot import MetricsCollector
from contract_analysis.observability.tracer import Span
from contract_analysis.observability.usage import ProviderUsage, usage_from_openai
from contract_analysis.runtime.errors import LLMConfigurationError
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.token_estimate import estimate_tokens_from_messages


def conversation_to_openai_messages(messages: list[ConversationMessage]) -> list[dict[str, Any]]:
    """Convert checkpointed conversation turns into OpenAI chat messages."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        item: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.role == "tool" and message.tool_call_id:
            item["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            item["tool_calls"] = [
                {
                    "id": call.tool_call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, default=str),
                    },
                }
                for call in message.tool_calls
            ]
        converted.append(item)
    return converted


_PROVIDER_ITEM_FIELDS = {
    "reasoning": ("type", "id", "summary", "content", "encrypted_content"),
    "function_call": ("type", "id", "call_id", "name", "arguments"),
    "message": ("type", "id", "role", "content"),
}


def dump_response_output_item(item: Any) -> dict[str, Any] | None:
    """Keep the Responses output fields needed to resume a later turn."""
    if hasattr(item, "model_dump"):
        raw = item.model_dump(mode="json", exclude_none=True)
    elif isinstance(item, dict):
        raw = dict(item)
    else:
        return None
    item_type = raw.get("type")
    fields = _PROVIDER_ITEM_FIELDS.get(str(item_type) if item_type is not None else "")
    if not fields:
        return None
    dumped = {key: raw[key] for key in fields if key in raw}
    return dumped or None


def responses_request_input(
    messages: list[ConversationMessage],
    previous_response_id: str | None = None,
) -> tuple[str | None, list[dict[str, Any]]]:
    """Return continuation id and only the new Responses input when possible."""
    previous = (previous_response_id or "").strip() or None
    if previous:
        last_assistant = -1
        for index, message in enumerate(messages):
            if message.role == "assistant":
                last_assistant = index
        if last_assistant >= 0:
            delta = messages[last_assistant + 1 :]
            if delta:
                return previous, conversation_to_responses_input(delta)
            # Keep provider continuity. Do not resend the complete history.
            return previous, [
                {
                    "role": "user",
                    "content": (
                        "Continue from the current analysis state. "
                        "The complete contract remains in the original conversation prefix."
                    ),
                }
            ]
    return None, conversation_to_responses_input(messages)


def previous_response_unavailable(exc: Exception) -> bool:
    text = str(exc).lower()
    return "previous_response" in text or "previous response" in text


def conversation_to_responses_input(messages: list[ConversationMessage]) -> list[dict[str, Any]]:
    """Convert checkpointed conversation turns into Responses API input items."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            converted.append(
                {
                    "type": "function_call_output",
                    "call_id": message.tool_call_id or "",
                    "output": message.content,
                }
            )
            continue
        if message.role == "assistant" and message.provider_items:
            converted.extend(dict(item) for item in message.provider_items)
            continue
        if message.role == "assistant" and message.tool_calls:
            if message.content:
                converted.append({"role": "assistant", "content": message.content})
            for call in message.tool_calls:
                converted.append(
                    {
                        "type": "function_call",
                        "call_id": call.tool_call_id,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, default=str),
                    }
                )
            continue
        converted.append({"role": message.role, "content": message.content})
    return converted


def chat_tools_to_responses_tools(tools: list[dict[str, object]] | None) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            continue
        converted.append(
            {
                "type": "function",
                "name": function.get("name"),
                "description": function.get("description"),
                "parameters": function.get("parameters"),
                "strict": bool(function.get("strict", True)),
            }
        )
    return converted


def _parse_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_unparsed": True}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return {}


def review_turn_from_completion(completion: Any) -> tuple[ReviewTurn, str]:
    """Map one OpenAI chat completion onto a ReviewTurn.

    Tool calls take priority. Review JSON is left unparsed here; the review
    agent validates it against StructuredReview. Transport failures such as
    refusal, truncation, or empty content are reported separately.
    """
    choice = (getattr(completion, "choices", None) or [None])[0]
    message = getattr(choice, "message", None) if choice is not None else None
    content = getattr(message, "content", None) or ""
    refusal = getattr(message, "refusal", None) if message is not None else None
    finish_reason = getattr(choice, "finish_reason", None) if choice is not None else None
    raw_calls = getattr(message, "tool_calls", None) or []
    tool_calls: list[ToolCall] = []
    for call in raw_calls:
        function = getattr(call, "function", None)
        name = getattr(function, "name", None) or getattr(call, "name", "") or ""
        arguments = getattr(function, "arguments", None)
        if arguments is None:
            arguments = getattr(call, "arguments", {})
        tool_calls.append(
            ToolCall(
                tool_call_id=str(getattr(call, "id", "") or ""),
                name=str(name),
                arguments=_parse_tool_arguments(arguments),
            )
        )
    assistant = ConversationMessage(role="assistant", content=content or "", tool_calls=tool_calls)
    if tool_calls:
        return ReviewTurn(message=assistant, tool_calls=tool_calls), "tool_calls"
    if refusal:
        return ReviewTurn(message=assistant), "refusal"
    if finish_reason in {"length", "content_filter"}:
        return ReviewTurn(message=assistant), "incomplete"
    if not (content or "").strip():
        return ReviewTurn(message=assistant), "empty"
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return ReviewTurn(message=assistant), "unstructured"
    if not isinstance(payload, dict):
        return ReviewTurn(message=assistant), "unstructured"
    return ReviewTurn(message=assistant), "json_received"


def review_turn_from_response(response: Any) -> tuple[ReviewTurn, str]:
    """Map one Responses API result onto a ReviewTurn."""
    tool_calls: list[ToolCall] = []
    texts: list[str] = []
    refusal = None
    for item in getattr(response, "output", None) or []:
        item_type = getattr(item, "type", None)
        if item_type == "function_call":
            tool_calls.append(
                ToolCall(
                    tool_call_id=str(getattr(item, "call_id", None) or getattr(item, "id", "") or ""),
                    name=str(getattr(item, "name", "") or ""),
                    arguments=_parse_tool_arguments(getattr(item, "arguments", {})),
                )
            )
            continue
        if item_type != "message":
            continue
        for part in getattr(item, "content", None) or []:
            part_type = getattr(part, "type", None)
            if part_type == "refusal":
                refusal = getattr(part, "refusal", None) or getattr(part, "text", None) or True
            elif part_type in {"output_text", "text"}:
                texts.append(getattr(part, "text", "") or "")
    content = "".join(texts) or (getattr(response, "output_text", None) or "")
    provider_items = [
        dumped
        for item in (getattr(response, "output", None) or [])
        if (dumped := dump_response_output_item(item)) is not None
    ]
    assistant = ConversationMessage(
        role="assistant",
        content=content or "",
        tool_calls=tool_calls,
        provider_items=provider_items,
    )
    if tool_calls:
        return ReviewTurn(message=assistant, tool_calls=tool_calls), "tool_calls"
    if refusal:
        return ReviewTurn(message=assistant), "refusal"
    status = getattr(response, "status", None)
    incomplete = getattr(response, "incomplete_details", None)
    reason = getattr(incomplete, "reason", None) if incomplete is not None else None
    if status == "incomplete" or reason in {"max_output_tokens", "content_filter"}:
        return ReviewTurn(message=assistant), "incomplete"
    if not (content or "").strip():
        return ReviewTurn(message=assistant), "empty"
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return ReviewTurn(message=assistant), "unstructured"
    if not isinstance(payload, dict):
        return ReviewTurn(message=assistant), "unstructured"
    return ReviewTurn(message=assistant), "json_received"


def review_turn_from_provider(completion: Any) -> tuple[ReviewTurn, str]:
    if getattr(completion, "choices", None) is None and getattr(completion, "output", None) is not None:
        return review_turn_from_response(completion)
    return review_turn_from_completion(completion)


class OpenAIReviewModel:
    """Direct OpenAI SDK invocation for the single review agent. Metrics only; no budgets."""

    def __init__(
        self,
        settings: Settings,
        *,
        logger: JsonlEventLogger | None = None,
        instrumentation: Any | None = None,
        collector: MetricsCollector | None = None,
        client: Any | None = None,
        model: str | None = None,
    ) -> None:
        self._settings = settings
        self._logger = logger
        self._instrumentation = instrumentation
        self._collector = collector or (
            instrumentation.collector if instrumentation is not None else MetricsCollector()
        )
        configured = (model or settings.contract_analysis_model).strip()
        if not configured:
            raise LLMConfigurationError("CONTRACT_ANALYSIS_MODEL must not be empty")
        self._model = configured
        timeout = settings.execution_limits.llm_request_timeout_seconds
        self._client = client or AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            max_retries=0,
            timeout=timeout,
        )
        self.last_transport_outcome: str | None = None
        self.last_response_id: str | None = None

    @property
    def model(self) -> str:
        return self._model

    @property
    def collector(self) -> MetricsCollector:
        return self._collector

    async def complete(
        self,
        messages: list[ConversationMessage],
        *,
        model: str,
        tools: list[dict[str, object]] | None = None,
        purpose: str = "initial_review",
        iteration: int | None = None,
        request_kind: str = "initial",
        previous_response_id: str | None = None,
        prompt_cache_key: str | None = None,
        validation_issue: str | None = None,
    ) -> ReviewTurn:
        requested = (model or "").strip() or self._model
        if requested != self._model:
            raise LLMConfigurationError(
                "model invocation must use the configured CONTRACT_ANALYSIS_MODEL"
            )
        completion = await self.invoke(
            messages,
            tools=tools,
            purpose=purpose,
            iteration=iteration,
            request_kind=request_kind,
            previous_response_id=previous_response_id,
            prompt_cache_key=prompt_cache_key,
            validation_issue=validation_issue,
        )
        turn, outcome = review_turn_from_provider(completion)
        self.last_transport_outcome = outcome
        instrumentation = self._instrumentation
        if instrumentation is not None:
            with instrumentation.structured_output_validation(iteration=iteration) as span:
                instrumentation.record_structured_output_outcome(
                    span,
                    outcome=outcome,
                    error_category=_transport_error_category(outcome),
                    model=self._model,
                    iteration=iteration,
                )
        return turn

    async def invoke(
        self,
        messages: list[ConversationMessage],
        *,
        tools: list[dict[str, object]] | None = None,
        purpose: str = "initial_review",
        iteration: int | None = None,
        request_kind: str = "initial",
        previous_response_id: str | None = None,
        prompt_cache_key: str | None = None,
        validation_issue: str | None = None,
    ) -> Any:
        use_responses = _supports_reasoning_effort(self._model)
        continuation_id = None
        if use_responses:
            continuation_id, openai_messages = responses_request_input(
                messages, previous_response_id
            )
        else:
            openai_messages = conversation_to_openai_messages(messages)
        estimated_input = estimate_tokens_from_messages(openai_messages)
        started_wall = datetime.now(timezone.utc)
        started = time.perf_counter()
        instrumentation = self._instrumentation
        span_inputs: dict[str, Any] = {
            "message_count": len(messages),
            "request_item_count": len(openai_messages),
            "tool_count": len(tools or []),
            "used_previous_response_id": bool(continuation_id),
            "estimated_input_tokens": estimated_input,
        }
        tracer = getattr(instrumentation, "tracer", None) if instrumentation is not None else None
        if tracer is not None and getattr(tracer, "content_mode", False):
            span_inputs["messages"] = openai_messages
        span_cm = (
            instrumentation.model_call(
                purpose=purpose,
                model=self._model,
                iteration=iteration,
                attempt=1,
                request_kind=request_kind,
                inputs=span_inputs,
                validation_issue=validation_issue,
            )
            if instrumentation is not None
            else _null_span()
        )
        if self._logger is not None:
            self._logger.emit(
                "llm_invoked",
                component="openai_review_model",
                iteration=iteration,
                operation="model_call",
                metadata={
                    "purpose": purpose,
                    "model": self._model,
                    "request_kind": request_kind,
                    "message_count": len(messages),
                    "tool_count": len(tools or []),
                    "estimated_input_tokens": estimated_input,
                    "used_previous_response_id": bool(continuation_id),
                    "request_item_count": len(openai_messages),
                    "validation_issue": validation_issue,
                    "started_at": started_wall.isoformat(),
                },
            )
        try:
            with span_cm as span:
                reasoning_effort = self._settings.contract_analysis_reasoning_effort
                if use_responses:
                    kwargs = {
                        "model": self._model,
                        "input": openai_messages,
                        "reasoning": {"effort": reasoning_effort},
                        "text": {"format": openai_review_text_format()},
                        "include": ["reasoning.encrypted_content"],
                    }
                    if reasoning_effort == "none":
                        kwargs["temperature"] = 0
                    if tools:
                        kwargs["tools"] = chat_tools_to_responses_tools(tools)
                    if prompt_cache_key:
                        kwargs["prompt_cache_key"] = prompt_cache_key
                    if continuation_id:
                        kwargs["previous_response_id"] = continuation_id
                    try:
                        completion = await self._client.responses.create(**kwargs)
                    except Exception as exc:
                        if not continuation_id or not previous_response_unavailable(exc):
                            raise
                        kwargs.pop("previous_response_id", None)
                        kwargs["input"] = conversation_to_responses_input(messages)
                        completion = await self._client.responses.create(**kwargs)
                    self.last_response_id = str(getattr(completion, "id", "") or "") or None
                else:
                    kwargs = {
                        "model": self._model,
                        "messages": openai_messages,
                        "temperature": 0,
                    }
                    if tools:
                        kwargs["tools"] = tools
                    kwargs["response_format"] = openai_review_response_format()
                    completion = await self._client.chat.completions.create(**kwargs)
                ended_wall = datetime.now(timezone.utc)
                duration = time.perf_counter() - started
                usage = usage_from_openai(
                    getattr(completion, "usage", None),
                    model_name=getattr(completion, "model", None) or self._model,
                    finish_reason=_finish_reason(completion),
                )
                tool_call_count = _tool_call_count(completion)
                cost = estimate_cost_usd(
                    usage.model_name or self._model,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                )
                self._collector.record_llm(
                    success=True,
                    retry=request_kind in {"retry", "repair"},
                    duration_seconds=duration,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cost_usd=cost,
                    model=usage.model_name or self._model,
                    assumptions=price_assumptions(usage.model_name or self._model),
                    correction=purpose
                    in {
                        "correction",
                        "structured_repair",
                        "schema_repair",
                        "business_correction",
                        "semantic_correction",
                    },
                    reassessment=purpose in {"reassessment", "human_reassessment"},
                )
                _record_trace_stats(
                    instrumentation,
                    retry=request_kind in {"retry", "repair"},
                    failed=False,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cost_usd=cost,
                )
                if span is not None:
                    self._finish_model_span(
                        span,
                        usage=usage,
                        duration_ms=duration * 1000,
                        started_wall=started_wall,
                        ended_wall=ended_wall,
                        tool_call_count=tool_call_count,
                        cost=cost,
                        purpose=purpose,
                        request_kind=request_kind,
                        outcome="success",
                        validation_issue=validation_issue,
                    )
                if self._logger is not None:
                    self._logger.emit(
                        "llm_completed",
                        component="openai_review_model",
                        iteration=iteration,
                        duration_ms=duration * 1000,
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        total_tokens=usage.total_tokens,
                        cached_input_tokens=usage.cached_input_tokens,
                        reasoning_tokens=usage.reasoning_tokens,
                        status="success",
                        operation="model_call",
                        metadata={
                            "purpose": purpose,
                            "model": self._model,
                            "tool_call_count": tool_call_count,
                            "ended_at": ended_wall.isoformat(),
                            "usage_source": "provider" if usage.available else "unavailable",
                            "validation_issue": validation_issue,
                            "cached_input_tokens": usage.cached_input_tokens,
                            "reasoning_tokens": usage.reasoning_tokens,
                            "estimated_cost_usd": cost,
                            "duration_ms": duration * 1000,
                        },
                    )
                return completion
        except Exception as exc:
            duration = time.perf_counter() - started
            category = categorize_error(exc)
            self._collector.record_llm(
                success=False,
                retry=request_kind in {"retry", "repair"},
                duration_seconds=duration,
                input_tokens=None,
                output_tokens=None,
                total_tokens=None,
                cached_input_tokens=None,
                reasoning_tokens=None,
                cost_usd=None,
                model=self._model,
                assumptions=price_assumptions(self._model),
            )
            _record_trace_stats(
                instrumentation,
                retry=request_kind in {"retry", "repair"},
                failed=True,
                input_tokens=None,
                output_tokens=None,
                cost_usd=None,
            )
            self._collector.record_provider_error(category)
            if self._logger is not None:
                self._logger.emit(
                    "llm_failed",
                    component="openai_review_model",
                    iteration=iteration,
                    duration_ms=duration * 1000,
                    status="failed",
                    error_category=category,
                    operation="model_call",
                    metadata={"purpose": purpose, "model": self._model},
                )
            if isinstance(exc, AuthenticationError):
                raise LLMConfigurationError("OpenAI authentication failed") from exc
            raise

    def _finish_model_span(
        self,
        span: Span,
        *,
        usage: ProviderUsage,
        duration_ms: float,
        started_wall: datetime,
        ended_wall: datetime,
        tool_call_count: int,
        cost: float | None,
        purpose: str,
        request_kind: str,
        outcome: str,
        validation_issue: str | None = None,
    ) -> None:
        try:
            span.add_metadata(
                {
                    "latency_ms": round(duration_ms, 3),
                    "started_at": started_wall.isoformat(),
                    "ended_at": ended_wall.isoformat(),
                    "provider_model": usage.model_name,
                    "usage_source": "provider" if usage.available else "unavailable",
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": usage.total_tokens,
                    "cached_input_tokens": usage.cached_input_tokens,
                    "reasoning_tokens": usage.reasoning_tokens,
                    "tool_call_count": tool_call_count,
                    "response_status": outcome,
                    "request_purpose": purpose,
                    "request_kind": request_kind,
                    "validation_issue": validation_issue,
                    "estimated_cost_usd": cost,
                    "cost_source": COST_SOURCE if cost is not None else None,
                    "price_assumptions": price_assumptions(usage.model_name or self._model),
                    "ttft_available": False,
                }
            )
            span.set_usage(usage.as_usage_metadata())
            span.set_outputs(
                {
                    "outcome": outcome,
                    "tool_call_count": tool_call_count,
                    "finish_reason": usage.finish_reason,
                }
            )
        except Exception:  # noqa: BLE001
            span.tracer.stats.record_internal_error()


def _record_trace_stats(
    instrumentation: Any | None,
    *,
    retry: bool,
    failed: bool,
    input_tokens: int | None,
    output_tokens: int | None,
    cost_usd: float | None,
) -> None:
    tracer = getattr(instrumentation, "tracer", None) if instrumentation is not None else None
    stats = getattr(tracer, "stats", None)
    if stats is None:
        return
    try:
        stats.record_llm(
            retry=retry,
            failed=failed,
            structured_failure=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
            concurrent=1,
        )
    except Exception:  # noqa: BLE001
        recorder = getattr(stats, "record_internal_error", None)
        if recorder is not None:
            recorder()


def _transport_error_category(outcome: str) -> str | None:
    if outcome in {"refusal", "incomplete", "empty", "unstructured"}:
        return "structured_output_transport"
    return None


def _supports_reasoning_effort(model: str) -> bool:
    name = (model or "").strip().lower()
    return name.startswith("gpt-5")


def _finish_reason(completion: Any) -> str | None:
    choices = getattr(completion, "choices", None) or []
    if choices:
        return getattr(choices[0], "finish_reason", None)
    status = getattr(completion, "status", None)
    incomplete = getattr(completion, "incomplete_details", None)
    reason = getattr(incomplete, "reason", None) if incomplete is not None else None
    if status == "incomplete":
        return str(reason or "incomplete")
    if status:
        return str(status)
    return None


def _tool_call_count(completion: Any) -> int:
    choices = getattr(completion, "choices", None) or []
    if choices:
        message = getattr(choices[0], "message", None)
        return len(getattr(message, "tool_calls", None) or [])
    return sum(
        1
        for item in (getattr(completion, "output", None) or [])
        if getattr(item, "type", None) == "function_call"
    )


@contextlib.contextmanager
def _null_span() -> Any:
    yield None
