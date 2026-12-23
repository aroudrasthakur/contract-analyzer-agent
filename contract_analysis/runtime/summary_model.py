"""Direct OpenAI SDK invocation for the presentation-only executive summary."""

from __future__ import annotations

import contextlib
import time
from datetime import datetime, timezone
from typing import Any

from openai import AsyncOpenAI, AuthenticationError

from contract_analysis.core.config import Settings
from contract_analysis.observability.cost import COST_SOURCE, estimate_cost_usd, price_assumptions
from contract_analysis.observability.errors import categorize_error
from contract_analysis.observability.snapshot import MetricsCollector
from contract_analysis.observability.tracer import Span
from contract_analysis.observability.usage import ProviderUsage, usage_from_openai
from contract_analysis.runtime.errors import LLMConfigurationError
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.token_estimate import estimate_tokens_from_text


def _supports_reasoning_effort(model: str) -> bool:
    name = (model or "").strip().lower()
    return name.startswith("gpt-5")


def _completion_text(completion: Any) -> str:
    choices = getattr(completion, "choices", None) or []
    if choices:
        message = getattr(choices[0], "message", None)
        return str(getattr(message, "content", "") or "")
    output_text = getattr(completion, "output_text", None)
    if output_text:
        return str(output_text)
    texts: list[str] = []
    for item in getattr(completion, "output", None) or []:
        for part in getattr(item, "content", None) or []:
            part_type = getattr(part, "type", None)
            if part_type in {"output_text", "text"}:
                texts.append(getattr(part, "text", "") or "")
    return "".join(texts)


class OpenAISummaryModel:
    """One presentation call. No tools, no review schema, no contract text."""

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
        configured = (model or settings.contract_analysis_summary_model).strip()
        if not configured:
            raise LLMConfigurationError("CONTRACT_ANALYSIS_SUMMARY_MODEL must not be empty")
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

    async def complete(self, *, system_prompt: str, user_payload: str) -> str:
        purpose = "executive_summary"
        estimated_input = estimate_tokens_from_text(system_prompt) + estimate_tokens_from_text(
            user_payload
        )
        started_wall = datetime.now(timezone.utc)
        started = time.perf_counter()
        instrumentation = self._instrumentation
        span_inputs: dict[str, Any] = {
            "message_count": 2,
            "tool_count": 0,
            "payload_chars": len(user_payload),
        }
        tracer = getattr(instrumentation, "tracer", None) if instrumentation is not None else None
        if tracer is not None and getattr(tracer, "content_mode", False):
            span_inputs["messages"] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ]
        span_cm = (
            instrumentation.model_call(
                purpose=purpose,
                model=self._model,
                attempt=1,
                request_kind="initial",
                inputs=span_inputs,
            )
            if instrumentation is not None
            else _null_span()
        )
        if self._logger is not None:
            self._logger.emit(
                "llm_invoked",
                component="openai_summary_model",
                operation="model_call",
                metadata={
                    "purpose": purpose,
                    "model": self._model,
                    "request_kind": "initial",
                    "message_count": 2,
                    "tool_count": 0,
                    "estimated_input_tokens": estimated_input,
                    "started_at": started_wall.isoformat(),
                },
            )
        try:
            with span_cm as span:
                completion = await self._invoke(system_prompt, user_payload)
                ended_wall = datetime.now(timezone.utc)
                duration = time.perf_counter() - started
                usage = usage_from_openai(
                    getattr(completion, "usage", None),
                    model_name=getattr(completion, "model", None) or self._model,
                    finish_reason=_finish_reason(completion),
                )
                cost = estimate_cost_usd(
                    usage.model_name or self._model,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                )
                self._collector.record_llm(
                    success=True,
                    retry=False,
                    duration_seconds=duration,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                    cached_input_tokens=usage.cached_input_tokens,
                    reasoning_tokens=usage.reasoning_tokens,
                    cost_usd=cost,
                    model=usage.model_name or self._model,
                    assumptions=price_assumptions(usage.model_name or self._model),
                )
                tracer = getattr(instrumentation, "tracer", None) if instrumentation is not None else None
                stats = getattr(tracer, "stats", None)
                if stats is not None:
                    stats.record_llm(
                        retry=False,
                        failed=False,
                        structured_failure=False,
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        cost_usd=cost,
                        concurrent=1,
                    )
                if span is not None:
                    self._finish_model_span(
                        span,
                        usage=usage,
                        duration_ms=duration * 1000,
                        started_wall=started_wall,
                        ended_wall=ended_wall,
                        cost=cost,
                    )
                text = _completion_text(completion)
                if self._logger is not None:
                    self._logger.emit(
                        "llm_completed",
                        component="openai_summary_model",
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
                            "ended_at": ended_wall.isoformat(),
                            "usage_source": "provider" if usage.available else "unavailable",
                            "output_chars": len(text),
                        },
                    )
                return text
        except Exception as exc:
            duration = time.perf_counter() - started
            category = categorize_error(exc)
            self._collector.record_llm(
                success=False,
                retry=False,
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
            tracer = getattr(self._instrumentation, "tracer", None) if self._instrumentation is not None else None
            stats = getattr(tracer, "stats", None)
            if stats is not None:
                stats.record_llm(
                    retry=False,
                    failed=True,
                    structured_failure=False,
                    input_tokens=None,
                    output_tokens=None,
                    cost_usd=None,
                    concurrent=1,
                )
            self._collector.record_provider_error(category)
            if self._logger is not None:
                self._logger.emit(
                    "llm_failed",
                    component="openai_summary_model",
                    duration_ms=duration * 1000,
                    status="failed",
                    error_category=category,
                    operation="model_call",
                    metadata={"purpose": purpose, "model": self._model},
                )
            if isinstance(exc, AuthenticationError):
                raise LLMConfigurationError("OpenAI authentication failed") from exc
            raise

    async def _invoke(self, system_prompt: str, user_payload: str) -> Any:
        if _supports_reasoning_effort(self._model):
            kwargs: dict[str, Any] = {
                "model": self._model,
                "input": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                "reasoning": {"effort": self._settings.contract_analysis_reasoning_effort},
            }
            if self._settings.contract_analysis_reasoning_effort == "none":
                kwargs["temperature"] = 0
            return await self._client.responses.create(**kwargs)
        return await self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_payload},
            ],
            temperature=0,
        )

    def _finish_model_span(
        self,
        span: Span,
        *,
        usage: ProviderUsage,
        duration_ms: float,
        started_wall: datetime,
        ended_wall: datetime,
        cost: float | None,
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
                    "tool_call_count": 0,
                    "response_status": "success",
                    "request_purpose": "executive_summary",
                    "request_kind": "initial",
                    "estimated_cost_usd": cost,
                    "cost_source": COST_SOURCE if cost is not None else None,
                    "price_assumptions": price_assumptions(usage.model_name or self._model),
                    "ttft_available": False,
                }
            )
            span.set_usage(usage.as_usage_metadata())
            span.set_outputs({"outcome": "success", "tool_call_count": 0})
        except Exception:  # noqa: BLE001
            span.tracer.stats.record_internal_error()


def _finish_reason(completion: Any) -> str | None:
    choices = getattr(completion, "choices", None) or []
    if choices:
        return getattr(choices[0], "finish_reason", None)
    status = getattr(completion, "status", None)
    return str(status) if status else None


@contextlib.contextmanager
def _null_span() -> Any:
    yield None
