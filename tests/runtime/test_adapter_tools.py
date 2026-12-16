"""Runtime adapter tool schema normalization."""

from __future__ import annotations

from contract_analysis.agents.tools import TOOL_HYBRID_SEARCH, tool_schemas_for
from contract_analysis.core.config import Settings
from contract_analysis.runtime.adapter import RuntimeAdapter, _lc_tools
from contract_analysis.runtime.context import Runtime


def test_lc_tools_accepts_openai_nested_function_schemas() -> None:
    schemas = tool_schemas_for(frozenset({TOOL_HYBRID_SEARCH}))
    bound = _lc_tools(schemas)
    assert len(bound) == 1
    assert bound[0]["function"]["name"] == TOOL_HYBRID_SEARCH


def test_runtime_adapter_calculator_delegates_to_engine(tmp_path) -> None:
    env = {
        "OPENAI_API_KEY": "sk-test-runtime-key",
        "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
        "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
    }
    runtime = Runtime.from_settings(
        Settings.from_env(env),
        analysis_id="adapter_tools_test",
        document_id="doc-test",
    )
    adapter = RuntimeAdapter(runtime)
    payload = adapter.calculator(
        "percentage",
        {"amount": "200", "rate": "15"},
    )
    assert payload["result"] == "30.00"
    assert payload["operation"] == "percentage"