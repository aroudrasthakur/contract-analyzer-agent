"""Runtime adapter tool schema normalization."""

from __future__ import annotations

from contract_analysis.agents.tools import TOOL_HYBRID_SEARCH, tool_schemas_for
from contract_analysis.runtime.adapter import _lc_tools


def test_lc_tools_accepts_openai_nested_function_schemas() -> None:
    schemas = tool_schemas_for(frozenset({TOOL_HYBRID_SEARCH}))
    bound = _lc_tools(schemas)
    assert len(bound) == 1
    assert bound[0]["function"]["name"] == TOOL_HYBRID_SEARCH