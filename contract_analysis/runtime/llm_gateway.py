"""Direct OpenAI SDK invocation for the single review agent."""

from __future__ import annotations

import contextlib
import json
import time
from datetime import datetime, timezone
from typing import Any

from openai import AsyncOpenAI, AuthenticationError

from contract_analysis.agents.provider_schema import provider_response_format
from contract_analysis.agents.review_parse import parse_structured_response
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


def review_turn_from_completion(completion: Any, *, schema_name: str | None = None) -> tuple[ReviewTurn, str]:
    """Map one OpenAI chat completion onto a ReviewTurn.

    Tool calls take priority. Structured findings are parsed only when the
    assistant content is JSON matching ``ReviewTurn`` fields other than the
    transport message. Parse failures leave findings empty and report the
    structured-output outcome separately.
    """
    choice = (getattr(completion, "choices", None) or [None])[0]
    message = getattr(choice, "message", None) if choice is not None else None
    content = getattr(message, "content", None) or ""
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
    if schema_name is not None:
        # Only transport-level tool calls can execute. A JSON body must be
        # reviewed against the selected response schema, not legacy ReviewTurn.
        finish_reason = getattr(choice, "finish_reason", None)
        problem = None
        if finish_reason == "length":
            problem = "Provider truncated the response. Use concise criterion reasoning and shared evidence."
        elif getattr(message, "refusal", None) or finish_reason == "content_filter":
            problem = "Provider did not return a review response."
        if problem:
            return ReviewTurn(message=assistant, response_problem=problem), "schema_failed"
        parsed, _ = parse_structured_response(content, schema_name=schema_name)
        return ReviewTurn(message=assistant), "parsed" if parsed is not None else "schema_failed"
    if not (content or "").strip():
        return ReviewTurn(message=assistant), "empty"
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return ReviewTurn(message=assistant), "unstructured"
    if not isinstance(payload, dict):
        return ReviewTurn(message=assistant), "unstructured"
    try:
        parsed = ReviewTurn.model_validate(
            {
                "message": assistant.model_dump(mode="json"),
                "tool_calls": payload.get("tool_calls") or [],
                "findings": payload.get("findings") or [],
                "classification": payload.get("classification"),
                "rule_applicability": payload.get("rule_applicability") or [],
                "rule_outcomes": payload.get("rule_outcomes") or [],
            }
        )
        return parsed, "parsed"
    except Exception:  # noqa: BLE001 - schema failure is reported, not raised here
        return ReviewTurn(message=assistant), "schema_failed"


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
        purpose: str = "review_agent",
        iteration: int | None = None,
        request_kind: str = "initial",
        schema_name: str | None = None,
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
            schema_name=schema_name,
        )
        turn, outcome = review_turn_from_completion(completion, schema_name=schema_name)
        instrumentation = self._instrumentation
        if instrumentation is not None:
            with instrumentation.structured_output_validation(iteration=iteration) as span:
                instrumentation.record_structured_output_outcome(
                    span,
                    outcome=outcome,
                    error_category="structured_output_validation" if outcome == "schema_failed" else None,
                )
        return turn

    async def invoke(
        self,
        messages: list[ConversationMessage],
        *,
        tools: list[dict[str, object]] | None = None,
        purpose: str = "review_agent",
        iteration: int | None = None,
        request_kind: str = "initial",
        schema_name: str | None = None,
    ) -> Any:
        openai_messages = conversation_to_openai_messages(messages)
        estimated_input = estimate_tokens_from_messages(messages)
        started_wall = datetime.now(timezone.utc)
        started = time.perf_counter()
        instrumentation = self._instrumentation
        span_inputs: dict[str, Any] = {
            "message_count": len(messages),
            "tool_count": len(tools or []),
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
                    "started_at": started_wall.isoformat(),
                },
            )
        try:
            with span_cm as span:
                kwargs: dict[str, Any] = {
                    "model": self._model,
                    "messages": openai_messages,
                    "temperature": 0,
                }
                if schema_name is not None:
                    kwargs["response_format"] = provider_response_format(schema_name)
                if tools:
                    kwargs["tools"] = tools
                    if schema_name is not None:
                        kwargs["parallel_tool_calls"] = False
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
                    retry=request_kind == "retry",
                    duration_seconds=duration,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cost_usd=cost,
                    model=usage.model_name or self._model,
                    assumptions=price_assumptions(usage.model_name or self._model),
                    correction=purpose in {"correction", "structured_repair"},
                    reassessment=purpose == "reassessment",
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
                        },
                    )
                return completion
        except Exception as exc:
            duration = time.perf_counter() - started
            category = categorize_error(exc)
            self._collector.record_llm(
                success=False,
                retry=request_kind == "retry",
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


def _finish_reason(completion: Any) -> str | None:
    choices = getattr(completion, "choices", None) or []
    if not choices:
        return None
    return getattr(choices[0], "finish_reason", None)


def _tool_call_count(completion: Any) -> int:
    choices = getattr(completion, "choices", None) or []
    if not choices:
        return 0
    message = getattr(choices[0], "message", None)
    return len(getattr(message, "tool_calls", None) or [])


@contextlib.contextmanager
def _null_span() -> Any:
    yield None
