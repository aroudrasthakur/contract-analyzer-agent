"""Instrumented async LLM gateway."""

from __future__ import annotations

import asyncio
import time
import uuid
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError
from pydantic import BaseModel

from contract_analysis.core.config import Settings
from contract_analysis.observability.cost import COST_SOURCE, estimate_cost_usd
from contract_analysis.observability.errors import categorize_error, is_structured_output_failure
from contract_analysis.observability.tracer import (
    Span,
    activate,
    current_span,
    disable_langchain_autotracing,
)
from contract_analysis.observability.usage import ProviderUsage, UsageCaptureHandler, usage_from_message
from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import BudgetManager
from contract_analysis.runtime.errors import (
    ActiveTimeExhaustedError,
    LLMConfigurationError,
)
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.token_estimate import estimate_tokens_from_messages

TSchema = TypeVar("TSchema", bound=BaseModel)

_TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError, asyncio.TimeoutError)
_MAX_OUTPUT_RESERVE = 4096
_REQUEST_KINDS = frozenset({"initial", "retry", "repair"})


def _usage_tokens(response: Any) -> tuple[int | None, int | None]:
    meta = getattr(response, "response_metadata", None) or {}
    usage = meta.get("token_usage") or meta.get("usage") or {}
    if not usage and hasattr(response, "usage_metadata") and response.usage_metadata:
        usage_meta = response.usage_metadata
        return (
            getattr(usage_meta, "input_tokens", None),
            getattr(usage_meta, "output_tokens", None),
        )
    return usage.get("prompt_tokens"), usage.get("completion_tokens")


class LLMGateway:
    """Single instrumented path for chat and structured LLM calls."""

    def __init__(
        self,
        settings: Settings,
        *,
        budget: BudgetManager,
        active_time: ActiveTimeTracker,
        logger: JsonlEventLogger,
    ) -> None:
        self._settings = settings
        self._budget = budget
        self._active_time = active_time
        self._logger = logger
        limits = settings.execution_limits
        self._client = ChatOpenAI(
            model=settings.contract_analysis_model,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=0,
            max_retries=0,
            timeout=limits.llm_request_timeout_seconds,
        )
        self._operation_timeout_cap = limits.operation_timeout_cap_seconds

    @property
    def recursion_limit(self) -> int:
        return self._settings.execution_limits.langgraph_recursion_limit

    async def invoke_chat(
        self,
        messages: list[BaseMessage],
        *,
        task_id: str | None,
        agent_role: str | None,
        tools: list | None = None,
        iteration: int | None = None,
        max_output_tokens: int = _MAX_OUTPUT_RESERVE,
        request_kind: str = "initial",
    ) -> Any:
        model = self._client.bind_tools(tools) if tools else self._client
        return await self._invoke(
            model,
            messages,
            task_id=task_id,
            agent_role=agent_role,
            iteration=iteration,
            max_output_tokens=max_output_tokens,
            mode="chat",
            request_kind=request_kind,
            tool_count=len(tools or []),
        )

    async def invoke_structured(
        self,
        messages: list[BaseMessage],
        schema: type[TSchema],
        *,
        task_id: str | None,
        agent_role: str | None,
        iteration: int | None = None,
        max_output_tokens: int = _MAX_OUTPUT_RESERVE,
        request_kind: str = "initial",
    ) -> TSchema:
        model = self._client.with_structured_output(schema)
        return await self._invoke(
            model,
            messages,
            task_id=task_id,
            agent_role=agent_role,
            iteration=iteration,
            max_output_tokens=max_output_tokens,
            mode="structured",
            request_kind=request_kind,
            schema_name=getattr(schema, "__name__", None),
        )

    async def _invoke(
        self,
        model: Any,
        messages: list[BaseMessage],
        *,
        task_id: str | None,
        agent_role: str | None,
        iteration: int | None,
        max_output_tokens: int,
        mode: str,
        request_kind: str = "initial",
        tool_count: int = 0,
        schema_name: str | None = None,
    ) -> Any:
        estimated_input = estimate_tokens_from_messages(messages)
        max_retries = 2
        attempt = 0
        last_error: Exception | None = None
        parent = current_span()
        if parent is not None:
            agent_role = agent_role or parent.metadata.get("agent_role")
            if iteration is None and isinstance(parent.metadata.get("iteration"), int):
                iteration = parent.metadata["iteration"]
        base_kind = request_kind if request_kind in _REQUEST_KINDS else "initial"

        while attempt <= max_retries:
            reservation_id = uuid.uuid4().hex
            started = time.perf_counter()
            llm_span = self._start_llm_span(
                parent,
                messages,
                mode=mode,
                request_kind=base_kind if attempt == 0 else "retry",
                attempt=attempt,
                task_id=task_id,
                agent_role=agent_role,
                iteration=iteration,
                estimated_input=estimated_input,
                max_output_tokens=max_output_tokens,
                tool_count=tool_count,
                schema_name=schema_name,
            )
            usage_capture = UsageCaptureHandler()
            concurrent = 0
            self._logger.emit(
                "llm_invoked",
                component="llm_gateway",
                agent_role=agent_role,
                task_id=task_id,
                iteration=iteration,
                metadata={"mode": mode, "attempt": attempt + 1},
            )
            try:
                timeout = self._active_time.operation_timeout_seconds(
                    cap=self._operation_timeout_cap
                )
                if timeout <= 0.0:
                    raise ActiveTimeExhaustedError("no active processing time remaining")

                async with self._budget.reserve_llm_call(
                    reservation_id=reservation_id,
                    estimated_input_tokens=estimated_input,
                    max_output_tokens=max_output_tokens,
                ):
                    concurrent = self._budget.in_flight_llm_count()
                    config = RunnableConfig(
                        run_name=f"contract_analysis_{mode}",
                        tags=["contract_analysis", mode],
                        callbacks=[usage_capture],
                    )
                    with activate(llm_span), disable_langchain_autotracing():
                        response = await asyncio.wait_for(
                            model.ainvoke(messages, config=config),
                            timeout=timeout,
                        )
                input_tokens, output_tokens = _usage_tokens(response)
                self._budget.reconcile_llm_call(
                    reservation_id,
                    actual_input_tokens=input_tokens,
                    actual_output_tokens=output_tokens,
                )
                duration_ms = (time.perf_counter() - started) * 1000
                self._logger.emit(
                    "llm_completed",
                    component="llm_gateway",
                    agent_role=agent_role,
                    task_id=task_id,
                    iteration=iteration,
                    duration_ms=duration_ms,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    status="success",
                    metadata={"mode": mode, "attempt": attempt + 1},
                )
                self._end_llm_span(
                    llm_span,
                    response=response,
                    capture=usage_capture.usage,
                    duration_ms=duration_ms,
                    attempt=attempt,
                    concurrent=concurrent,
                    budget_input=input_tokens,
                    budget_output=output_tokens,
                )
                return response
            except AuthenticationError as exc:
                self._budget.reconcile_llm_call(
                    reservation_id,
                    actual_input_tokens=None,
                    actual_output_tokens=None,
                )
                self._logger.emit(
                    "llm_failed",
                    component="llm_gateway",
                    agent_role=agent_role,
                    task_id=task_id,
                    iteration=iteration,
                    status="failed",
                    error_category="authentication",
                    metadata={"mode": mode},
                )
                self._fail_llm_span(
                    llm_span, exc, started=started, attempt=attempt, concurrent=concurrent,
                    capture=usage_capture.usage, retryable=False,
                )
                raise LLMConfigurationError(str(exc)) from exc
            except _TRANSIENT_ERRORS as exc:
                self._budget.reconcile_llm_call(
                    reservation_id,
                    actual_input_tokens=None,
                    actual_output_tokens=None,
                )
                last_error = exc
                duration_ms = (time.perf_counter() - started) * 1000
                self._logger.emit(
                    "llm_failed",
                    component="llm_gateway",
                    agent_role=agent_role,
                    task_id=task_id,
                    iteration=iteration,
                    duration_ms=duration_ms,
                    status="retryable",
                    error_category=exc.__class__.__name__,
                    metadata={"mode": mode, "attempt": attempt + 1},
                )
                self._fail_llm_span(
                    llm_span, exc, started=started, attempt=attempt, concurrent=concurrent,
                    capture=usage_capture.usage, retryable=attempt < max_retries,
                )
                attempt += 1
                if attempt > max_retries:
                    break
                await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
            except Exception as exc:
                self._budget.reconcile_llm_call(
                    reservation_id,
                    actual_input_tokens=None,
                    actual_output_tokens=None,
                )
                self._logger.emit(
                    "llm_failed",
                    component="llm_gateway",
                    agent_role=agent_role,
                    task_id=task_id,
                    iteration=iteration,
                    status="failed",
                    error_category=exc.__class__.__name__,
                    metadata={"mode": mode, "attempt": attempt + 1},
                )
                self._fail_llm_span(
                    llm_span, exc, started=started, attempt=attempt, concurrent=concurrent,
                    capture=usage_capture.usage, retryable=False,
                )
                raise

        assert last_error is not None
        raise last_error

    # ----------------------------------------------------------- tracing hooks
    def _start_llm_span(
        self,
        parent: Span | None,
        messages: list[BaseMessage],
        *,
        mode: str,
        request_kind: str,
        attempt: int,
        task_id: str | None,
        agent_role: str | None,
        iteration: int | None,
        estimated_input: int,
        max_output_tokens: int,
        tool_count: int,
        schema_name: str | None,
    ) -> Span | None:
        if parent is None:
            return None
        model_name = self._settings.contract_analysis_model
        roles: dict[str, int] = {}
        for message in messages:
            roles[message.type] = roles.get(message.type, 0) + 1
        inputs: dict[str, Any] = {
            "message_count": len(messages),
            "message_roles": roles,
            "tool_count": tool_count,
        }
        if parent.tracer.content_mode:
            inputs["messages"] = [
                {"role": m.type, "content": m.content} for m in messages
            ]
        return parent.child(
            "Structured Output Generation" if mode == "structured" else "LLM Call",
            run_type="llm",
            inputs=inputs,
            metadata={
                "ls_provider": "openai",
                "ls_model_name": model_name,
                "model": model_name,
                "agent_role": agent_role,
                "task_id": task_id,
                "iteration": iteration,
                "llm_mode": mode,
                "request_kind": request_kind,
                "attempt": attempt + 1,
                "retry_count": attempt,
                "structured_schema": schema_name,
                "estimated_input_tokens": estimated_input,
                "max_output_tokens": max_output_tokens,
            },
            tags=["llm", mode, request_kind],
        )

    def _end_llm_span(
        self,
        span: Span | None,
        *,
        response: Any,
        capture: ProviderUsage,
        duration_ms: float,
        attempt: int,
        concurrent: int,
        budget_input: int | None,
        budget_output: int | None,
    ) -> None:
        if span is None:
            return
        try:
            usage = capture if capture.available else usage_from_message(response)
            model_name = usage.model_name or self._settings.contract_analysis_model
            cost = estimate_cost_usd(
                model_name,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
            )
            outputs: dict[str, Any] = {
                "outcome": "success",
                "tool_call_count": len(getattr(response, "tool_calls", None) or []),
                "finish_reason": usage.finish_reason,
            }
            if span.tracer.content_mode:
                outputs["response"] = _response_content(response)
            span.add_metadata(
                {
                    "latency_ms": round(duration_ms, 3),
                    "time_to_first_token_ms": None,
                    "ttft_available": False,
                    "provider_model": usage.model_name,
                    "usage_source": "provider" if usage.available else "unavailable",
                    "budget_charged_input_tokens": budget_input,
                    "budget_charged_output_tokens": budget_output,
                    "concurrent_llm_requests": concurrent,
                    "estimated_cost_usd": cost,
                    "cost_source": COST_SOURCE if cost is not None else None,
                    "structured_output_validation_failed": False,
                }
            )
            span.set_usage(usage.as_usage_metadata())
            span.tracer.stats.record_llm(
                retry=attempt > 0,
                failed=False,
                structured_failure=False,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=cost,
                concurrent=concurrent,
            )
            span.end(outputs=outputs)
        except Exception:  # noqa: BLE001 - tracing must not affect the response
            span.tracer.stats.record_internal_error()

    def _fail_llm_span(
        self,
        span: Span | None,
        exc: BaseException,
        *,
        started: float,
        attempt: int,
        concurrent: int,
        capture: ProviderUsage,
        retryable: bool,
    ) -> None:
        if span is None:
            return
        try:
            structured_failure = is_structured_output_failure(exc)
            category = categorize_error(exc)
            cost = estimate_cost_usd(
                capture.model_name or self._settings.contract_analysis_model,
                input_tokens=capture.input_tokens,
                output_tokens=capture.output_tokens,
            )
            span.add_metadata(
                {
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                    "time_to_first_token_ms": None,
                    "ttft_available": False,
                    "usage_source": "provider" if capture.available else "unavailable",
                    "concurrent_llm_requests": concurrent,
                    "structured_output_validation_failed": structured_failure,
                    "will_retry": retryable,
                    "estimated_cost_usd": cost,
                    "cost_source": COST_SOURCE if cost is not None else None,
                }
            )
            span.set_usage(capture.as_usage_metadata())
            span.tracer.stats.record_llm(
                retry=attempt > 0,
                failed=not capture.available,
                structured_failure=structured_failure,
                input_tokens=capture.input_tokens,
                output_tokens=capture.output_tokens,
                cost_usd=cost,
                concurrent=concurrent,
            )
            span.end(
                outputs={"outcome": "retryable_error" if retryable else "failed"},
                error=category,
            )
        except Exception:  # noqa: BLE001
            span.tracer.stats.record_internal_error()


def _response_content(response: Any) -> Any:
    if isinstance(response, BaseModel):
        return response.model_dump(mode="json")
    content = getattr(response, "content", None)
    tool_calls = getattr(response, "tool_calls", None) or []
    return {
        "content": content,
        "tool_calls": [
            {"name": c.get("name"), "args": c.get("args")} if isinstance(c, dict) else str(c)
            for c in tool_calls
        ],
    }