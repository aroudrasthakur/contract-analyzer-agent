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
        self._client = ChatOpenAI(
            model=settings.contract_analysis_model,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=0,
            max_retries=0,
            timeout=30,
        )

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
    ) -> Any:
        estimated_input = estimate_tokens_from_messages(messages)
        max_retries = 2
        attempt = 0
        last_error: Exception | None = None

        while attempt <= max_retries:
            reservation_id = uuid.uuid4().hex
            started = time.perf_counter()
            self._logger.emit(
                "llm_invoked",
                component="llm_gateway",
                agent_role=agent_role,
                task_id=task_id,
                iteration=iteration,
                metadata={"mode": mode, "attempt": attempt + 1},
            )
            try:
                timeout = self._active_time.operation_timeout_seconds(cap=30.0)
                if timeout <= 0.0:
                    raise ActiveTimeExhaustedError("no active processing time remaining")

                async with self._budget.reserve_llm_call(
                    reservation_id=reservation_id,
                    estimated_input_tokens=estimated_input,
                    max_output_tokens=max_output_tokens,
                ):
                    config = RunnableConfig(
                        run_name=f"contract_analysis_{mode}",
                        tags=["contract_analysis", mode],
                    )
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
                raise

        assert last_error is not None
        raise last_error