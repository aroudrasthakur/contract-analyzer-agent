"""LLM gateway accounting and retry tests."""

from __future__ import annotations

import uuid
from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from openai import APIConnectionError
from httpx import Request

from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import BudgetManager
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.llm_gateway import LLMGateway


class _FakeResponse:
    def __init__(self) -> None:
        self.response_metadata = {"token_usage": {"prompt_tokens": 3, "completion_tokens": 4}}


class _FlakyModel:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None) -> _FakeResponse:
        self.calls += 1
        if self.calls == 1:
            raise APIConnectionError(request=Request("POST", "https://example.com"))
        return _FakeResponse()

    def bind_tools(self, tools: Any) -> _FlakyModel:
        return self

    def with_structured_output(self, schema: Any) -> _FlakyModel:
        return self


@pytest.mark.asyncio
async def test_retry_attempts_count_against_llm_budget(settings, doc_id: str) -> None:
    active = ActiveTimeTracker(settings.execution_limits)
    budget = BudgetManager(settings.execution_limits, active_time=active)
    logger = JsonlEventLogger(
        settings.contract_analysis_log_path,
        analysis_id="analysis-test",
        thread_id="analysis-test",
    )
    gateway = LLMGateway(
        settings,
        budget=budget,
        active_time=active,
        logger=logger,
    )
    gateway._client = _FlakyModel()  # type: ignore[assignment]

    await gateway.invoke_chat(
        [HumanMessage(content="hello")],
        task_id="task",
        agent_role="FINANCIAL",
        max_output_tokens=50,
    )
    snap = budget.snapshot()
    assert snap.llm_calls == 2