"""Integration: fallback planning must dispatch specialists without KeyError."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pymupdf
import pytest
from pydantic import ValidationError

from contract_analysis.agents.runtime import LLMResponse
from contract_analysis.agents.schemas import SpecialistFindingsOutput
from contract_analysis.core.state import initial_execution_budget
from contract_analysis.graph.builder import compile_analysis_graph
from contract_analysis.planning import create_fallback_plan
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.checkpoints import CheckpointSession
from contract_analysis.runtime.context import Runtime


def _build_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.asyncio
async def test_fallback_plan_specialists_do_not_keyerror(tmp_path):
    pdf_path = tmp_path / "contract.pdf"
    pdf_path.write_bytes(
        _build_pdf_bytes(
            "1. Parties. Alpha Corp and Beta LLC. "
            "Fees are due within thirty (30) days."
        )
    )

    from contract_analysis.core.config import Settings

    settings = Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
        }
    )
    settings.ensure_runtime_dirs()
    runtime = Runtime.from_settings(
        settings,
        analysis_id="fallback_workers",
        document_id="pending",
        execution_budget=initial_execution_budget(),
    )
    adapter = RuntimeAdapter(runtime)

    validation_err = ValidationError.from_exception_data(
        "PlanDraft",
        [{"type": "missing", "loc": ("tasks",), "input": {}}],
    )

    async def failing_structured_llm(*_args, **_kwargs):
        raise validation_err

    output = SpecialistFindingsOutput(findings=[])

    async def fake_create_plan(state, _rt):
        return create_fallback_plan(
            state,
            reason=(
                "Planning LLM failed (ValidationError: tasks: Field required); "
                "using deterministic fallback plan."
            ),
        )

    async def fake_invoke_llm(self, messages, **_kwargs):
        return LLMResponse(content="No tools needed.", tool_calls=[])

    async def fake_embed(texts, **_kwargs):
        return [[0.1, 0.2, 0.3] for _ in texts]

    with (
        patch.object(adapter, "structured_llm", side_effect=failing_structured_llm),
        patch("contract_analysis.graph.builder.create_plan", side_effect=fake_create_plan),
        patch("contract_analysis.graph.builder.replan", side_effect=fake_create_plan),
        patch.object(
            RuntimeAdapter,
            "invoke_structured",
            AsyncMock(return_value=output),
        ),
        patch.object(RuntimeAdapter, "invoke_llm", fake_invoke_llm),
        patch.object(adapter.runtime.embeddings, "embed_texts", side_effect=fake_embed),
    ):
        async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
            compiled = compile_analysis_graph(checkpointer=checkpointer)
            config = {
                "configurable": {
                    "thread_id": "fallback_workers",
                    "runtime_adapter": adapter,
                    "pdf_path": str(pdf_path),
                    "interactive": False,
                },
                "recursion_limit": settings.execution_limits.langgraph_recursion_limit,
            }
            final = await compiled.ainvoke(
                {
                    "analysis_id": "fallback_workers",
                    "execution_budget": initial_execution_budget(),
                },
                config,
            )

    errors = final.get("errors") or []
    key_errors = [e for e in errors if "KeyError" in e]
    assert not key_errors, errors
    assert final.get("findings")