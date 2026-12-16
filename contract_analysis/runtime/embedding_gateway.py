"""Instrumented async embedding gateway."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, APITimeoutError, AuthenticationError, RateLimitError

from contract_analysis.core.config import Settings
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
        self._client = OpenAIEmbeddings(
            model=settings.contract_analysis_embedding_model,
            api_key=settings.openai_api_key.get_secret_value(),
            max_retries=0,
            timeout=30,
        )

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
            self._budget.reserve_embedding_tokens(estimated)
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
                    timeout = self._active_time.operation_timeout_seconds(cap=30.0)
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
                    break
                except AuthenticationError as exc:
                    self._budget.reconcile_embedding_tokens(
                        reserved_tokens=estimated,
                        actual_tokens=None,
                    )
                    raise LLMConfigurationError(str(exc)) from exc
                except _TRANSIENT_ERRORS:
                    attempt += 1
                    if attempt > max_retries:
                        self._budget.reconcile_embedding_tokens(
                            reserved_tokens=estimated,
                            actual_tokens=None,
                        )
                        raise
                    await asyncio.sleep(0.5 * (2 ** (attempt - 1)))
                except Exception:
                    self._budget.reconcile_embedding_tokens(
                        reserved_tokens=estimated,
                        actual_tokens=None,
                    )
                    raise
        return vectors


def _embedding_usage_tokens(
    vectors: list[list[float]], batch: list[str]
) -> int | None:
    _ = vectors
    return sum(estimate_tokens_from_text(text) for text in batch)