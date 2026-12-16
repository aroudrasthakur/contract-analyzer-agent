from __future__ import annotations

import pytest

from contract_analysis.agents.loop import run_tool_loop
from contract_analysis.agents.tools import (
    TOOL_CALCULATOR,
    allowed_tools_for_role,
    allowed_tools_for_verification,
    validate_tool_args,
)
from contract_analysis.core.models import SpecialistRole
from contract_analysis.agents.runtime import LLMResponse, LLMToolCall
from tests.agents.conftest import MockRuntime


def test_tool_permissions() -> None:
    fin = allowed_tools_for_role(SpecialistRole.FINANCIAL)
    comp = allowed_tools_for_role(SpecialistRole.COMPLETENESS)
    verify = allowed_tools_for_verification()
    assert TOOL_CALCULATOR in fin
    assert TOOL_CALCULATOR not in comp
    assert TOOL_CALCULATOR in verify


def test_validate_tool_args_rejects_bad_query() -> None:
    with pytest.raises(ValueError):
        validate_tool_args("hybrid_search", {"query": "  "})


@pytest.mark.asyncio
async def test_invalid_tool_rejected_in_loop() -> None:
    runtime = MockRuntime()
    runtime.llm_queue = [
        LLMResponse(
            tool_calls=[
                LLMToolCall(
                    id="1",
                    name="shell_exec",
                    args={"command": "rm"},
                )
            ]
        ),
        LLMResponse(content="done"),
    ]
    messages = [{"role": "user", "content": "test"}]
    allowed = allowed_tools_for_role(SpecialistRole.FINANCIAL)
    await run_tool_loop(
        runtime,
        messages,
        allowed_tools=allowed,
        tool_schemas=[],
        task_id="task_1",
    )
    tool_contents = [m["content"] for m in messages if m.get("role") == "tool"]
    assert any("not permitted" in c for c in tool_contents)


@pytest.mark.asyncio
async def test_retrieval_budget_enforced() -> None:
    runtime = MockRuntime(
        settings=__import__(
            "contract_analysis.core.config", fromlist=["Settings"]
        ).Settings(
            openai_api_key="sk-test",
            execution_limits=__import__(
                "contract_analysis.core.config", fromlist=["ExecutionLimits"]
            ).ExecutionLimits(
                unlimited_execution=False,
                max_retrieval_calls_per_task=1,
            ),
        )
    )
    runtime.llm_queue = [
        LLMResponse(
            tool_calls=[
                LLMToolCall(id="a", name="hybrid_search", args={"query": "payment"}),
                LLMToolCall(id="b", name="hybrid_search", args={"query": "fees"}),
            ]
        ),
        LLMResponse(content="done"),
    ]
    messages = [{"role": "user", "content": "test"}]
    allowed = allowed_tools_for_role(SpecialistRole.FINANCIAL)
    await run_tool_loop(
        runtime,
        messages,
        allowed_tools=allowed,
        tool_schemas=[],
        task_id="budget_task",
    )
    assert runtime.retrieval_calls == 1
    tool_contents = [m["content"] for m in messages if m.get("role") == "tool"]
    assert any("budget exhausted" in c for c in tool_contents)


@pytest.mark.asyncio
async def test_calculator_invoked() -> None:
    runtime = MockRuntime()
    runtime.llm_queue = [
        LLMResponse(
            tool_calls=[
                LLMToolCall(
                    id="c",
                    name="calculator",
                    args={"operation": "add", "operands": {"values": [10, 20]}},
                )
            ]
        ),
        LLMResponse(content="done"),
    ]
    messages = [{"role": "user", "content": "test"}]
    allowed = allowed_tools_for_role(SpecialistRole.FINANCIAL)
    await run_tool_loop(
        runtime,
        messages,
        allowed_tools=allowed,
        tool_schemas=[],
        task_id="calc_task",
    )
    assert runtime.calculator_calls
    assert runtime.calculator_calls[0]["operation"] == "add"