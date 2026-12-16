"""LangChain calculator tool schema tests."""

from __future__ import annotations

from contract_analysis.tools import build_calculator_tool


def test_langchain_tool_executes_add() -> None:
    tool = build_calculator_tool()
    output = tool.invoke({"operation": "add", "operands": {"a": "2", "b": "3"}})
    assert output["result"] == "5.00"