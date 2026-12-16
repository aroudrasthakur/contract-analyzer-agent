"""Instrumented async embedding gateway."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError

from contract_analysis.core.config import Settings
from contract_analysis.observability.cost import COST_SOURCE, estimate_cost_usd
from contract_analysis.observability.errors import categorize_error
from contract_analysis.observability.tracer import Span, current_span
from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import BudgetManager
from contract_analysis.runtime.errors import ActiveTimeExhaustedError, LLMConfigurationError
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.token_estimate import estimate_tokens_from_text

_TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError, asyncio.TimeoutError)


class EmbeddingGateway:
    """Batched embedding requests with token accounting."""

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
        self._client = OpenAIEmbeddings(
            model=settings.contract_analysis_embedding_model,
            api_key=settings.openai_api_key.get_secret_value(),
            max_retries=0,
            timeout=limits.llm_request_timeout_seconds,
        )
        self._operation_timeout_cap = limits.operation_timeout_cap_seconds

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_id: str | None = None,
        batch_size: int = 64,
    ) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            estimated = sum(estimate_tokens_from_text(text) for text in batch)
            span = self._start_span(batch, estimated=estimated, task_id=task_id)
            try:
                self._budget.reserve_embedding_tokens(estimated)
            except Exception as exc:
                _end_span(span, error=categorize_error(exc), attempts=0)
                raise
            max_retries = 2
            attempt = 0
            started = time.perf_counter()
            self._logger.emit(
                "embedding_requested",
                component="embedding_gateway",
                task_id=task_id,
                metadata={"batch_size": len(batch)},
            )
            while attempt <= max_retries:
                try:
                    timeout = self._active_time.operation_timeout_seconds(
                        cap=self._operation_timeout_cap
                    )
                    if timeout <= 0.0:
                        raise ActiveTimeExhaustedError("no active processing time remaining")
                    result: list[list[float]] = await asyncio.wait_for(
                        self._client.aembed_documents(batch),
                        timeout=timeout,
                    )
                    actual_tokens = _embedding_usage_tokens(result, batch)
                    self._budget.reconcile_embedding_tokens(
                        reserved_tokens=estimated,
                        actual_tokens=actual_tokens,
                    )
                    duration_ms = (time.perf_counter() - started) * 1000
                    self._logger.emit(
                        "embedding_completed",
                        component="embedding_gateway",
                        task_id=task_id,
                        duration_ms=duration_ms,
                        input_tokens=actual_tokens,
                        status="success",
                        metadata={"batch_size": len(batch)},
                    )
                    vectors.extend(result)
                    _end_span(
                        span,
                        attempts=attempt + 1,
                        latency_ms=duration_ms,
                        estimated_tokens=actual_tokens,
                        model=self._settings.contract_analysis_embedding_model,
                    )
                    break
                except AuthenticationError as exc:
                    self._budget.reconcile_embedding_tokens(
                        reserved_tokens=estimated,
                        actual_tokens=None,
                    )
                    _end_span(span, error=categorize_error(exc), attempts=attempt + 1)
                    raise LLMConfigurationError(str(exc)) from exc
                except _TRANSIENT_ERRORS as exc:
                    attempt += 1
                    if attempt > max_retries:
                        self._budget.reconcile_embedding_tokens(
                            reserved_tokens=estimated,
                            actual_tokens=None,
                        )
                        _end_span(span, error=categorize_error(exc), attempts=attempt)
                        raise
                    await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                except Exception as exc:
                    self._budget.reconcile_embedding_tokens(
                        reserved_tokens=estimated,
                        actual_tokens=None,
                    )
                    _end_span(span, error=categorize_error(exc), attempts=attempt + 1)
                    raise
        return vectors

    def _start_span(self, batch: list[str], *, estimated: int, task_id: str | None) -> Span | None:
        parent = current_span()
        if parent is None:
            return None
        inputs: dict[str, Any] = {"batch_size": len(batch)}
        if parent.tracer.content_mode:
            inputs["texts"] = [text[:500] for text in batch]
        return parent.child(
            "Embedding Generation",
            run_type="embedding",
            inputs=inputs,
            metadata={
                "model": self._settings.contract_analysis_embedding_model,
                "ls_provider": "openai",
                "ls_model_name": self._settings.contract_analysis_embedding_model,
                "embedding_task_id": task_id,
                "batch_size": len(batch),
                "estimated_tokens": estimated,
                "usage_source": "estimated",
            },
            tags=["embedding"],
        )


def _end_span(
    span: Span | None,
    *,
    attempts: int,
    error: str | None = None,
    latency_ms: float | None = None,
    estimated_tokens: int | None = None,
    model: str | None = None,
) -> None:
    if span is None:
        return
    try:
        cost = None
        if error is None and estimated_tokens is not None:
            cost = estimate_cost_usd(model, input_tokens=estimated_tokens, output_tokens=0)
            span.tracer.stats.record_embedding(estimated_tokens=estimated_tokens, cost_usd=cost)
        span.add_metadata(
            {
                "attempts": attempts,
                "retry_count": max(0, attempts - 1),
                "latency_ms": round(latency_ms, 3) if latency_ms is not None else None,
                "estimated_cost_usd": cost,
                "cost_source": COST_SOURCE if cost is not None else None,
            }
        )
        span.end(
            outputs={"outcome": "failed" if error else "success"},
            error=error,
        )
    except Exception:  # noqa: BLE001
        span.tracer.stats.record_internal_error()


def _embedding_usage_tokens(
    vectors: list[list[float]], batch: list[str]
) -> int | None:
    _ = vectors
    return sum(estimate_tokens_from_text(text) for text in batch)