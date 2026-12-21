"""Graph traces through OpenAIReviewModel with a mocked OpenAI client."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from contract_analysis.core.config import Settings
from contract_analysis.graph.execution import resume_review, start_review
from contract_analysis.observability.instrument import (
    SPAN_CITATION_VALIDATION,
    SPAN_DOCUMENT_INGESTION,
    SPAN_HUMAN_REVIEW_INTERRUPT,
    SPAN_HUMAN_REVIEW_PREPARATION,
    SPAN_MODEL_CALL,
    SPAN_PAGE_LOOKUP,
    SPAN_REPORT_GENERATION,
    SPAN_REVIEW_AGENT,
    SPAN_RULE_COVERAGE,
    SPAN_TOOL_EXECUTION,
)
from tests.integration.review_helpers import (
    LIABILITY_QUOTE,
    complete_review_payload,
    write_contract_pdf,
)
from tests.observability.conftest import FakeLangSmithClient, make_tracer

PAGE_QUOTE = "Customer shall pay a monthly fee of $1,000.00."
SECRET_MARKERS = (
    "Northbridge Analytics LLC",
    "monthly fee of $1,000.00",
    LIABILITY_QUOTE,
    "sk-test-production-trace",
    "lsv2_pt_fake_test_key_0000",
)


class _Usage:
    def __init__(
        self,
        *,
        prompt: int,
        completion: int,
        total: int,
        cached: int,
        reasoning: int,
    ) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total
        self.prompt_tokens_details = SimpleNamespace(cached_tokens=cached)
        self.completion_tokens_details = SimpleNamespace(reasoning_tokens=reasoning)


class ScriptedAsyncOpenAI:
    """Minimal AsyncOpenAI stand-in. Production OpenAIReviewModel stays active."""

    instances: list["ScriptedAsyncOpenAI"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.init_kwargs = kwargs
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)
        self._script = type(self).script
        ScriptedAsyncOpenAI.instances.append(self)

    script: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        await asyncio.sleep(0.01)
        if not self._script:
            raise RuntimeError("no scripted OpenAI completion")
        item = self._script.pop(0)
        tool_calls = []
        for call in item.get("tool_calls") or []:
            tool_calls.append(
                SimpleNamespace(
                    id=call["id"],
                    function=SimpleNamespace(
                        name=call["name"],
                        arguments=json.dumps(call["arguments"]),
                    ),
                )
            )
        message = SimpleNamespace(content=item.get("content") or "", tool_calls=tool_calls)
        usage = item["usage"]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=item.get("finish_reason", "stop"))],
            usage=usage,
            model=kwargs.get("model"),
        )


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-production-trace",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        }
    )


def _install_client(monkeypatch: pytest.MonkeyPatch, script: list[dict[str, Any]]) -> None:
    ScriptedAsyncOpenAI.instances = []
    ScriptedAsyncOpenAI.script = script
    monkeypatch.setattr(
        "contract_analysis.runtime.llm_gateway.AsyncOpenAI",
        ScriptedAsyncOpenAI,
    )
    monkeypatch.setattr(
        "contract_analysis.runtime.summary_model.AsyncOpenAI",
        ScriptedAsyncOpenAI,
    )


def _tool_turn() -> dict[str, Any]:
    return {
        "content": "",
        "tool_calls": [
            {
                "id": "call_page",
                "name": "lookup_page",
                "arguments": {"page_number": 1},
            }
        ],
        "usage": _Usage(prompt=20, completion=5, total=25, cached=4, reasoning=1),
        "finish_reason": "tool_calls",
    }


def _summary_turn() -> dict[str, Any]:
    return {
        "content": "The services agreement sets a monthly fee and a liability cap.",
        "tool_calls": [],
        "usage": _Usage(prompt=8, completion=4, total=12, cached=1, reasoning=0),
    }


def _json_turn(payload: dict[str, Any], *, prompt: int = 30, completion: int = 10) -> dict[str, Any]:
    return {
        "content": json.dumps(payload),
        "tool_calls": [],
        "usage": _Usage(
            prompt=prompt,
            completion=completion,
            total=prompt + completion,
            cached=6,
            reasoning=2,
        ),
    }


def _human_payload() -> dict[str, Any]:
    return complete_review_payload(
        findings=[
            {
                "finding_id": "finding_liability",
                "rule_id": "RSK-01",
                "title": "Liability cap interpretation",
                "observation": "The cap may or may not include the onboarding charge.",
                "status": "AMBIGUOUS",
                "severity": "HIGH",
                "confidence": "LOW",
                "reasoning": "Fees paid could mean monthly fees only or all charges.",
                "evidence": [{"page_number": 2, "exact_quote": LIABILITY_QUOTE}],
                "alternative_interpretations": [
                    "The cap includes only monthly fees.",
                    "The cap includes monthly fees and the onboarding charge.",
                ],
                "verification_status": "AMBIGUOUS",
            }
        ],
        verification_results=[
            {
                "finding_id": "finding_liability",
                "verdict": "AMBIGUOUS",
                "explanation": "The cap language supports more than one reading.",
            }
        ],
        review_status="needs_human",
        needs_human_judgment=True,
    )


@pytest.mark.asyncio
async def test_production_model_graph_trace_hierarchy_tokens_and_privacy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_pt_fake_test_key_0000")
    _install_client(
        monkeypatch,
        [_tool_turn(), _json_turn(complete_review_payload()), _summary_turn()],
    )
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="prod_trace",
        interactive=False,
        tracer=tracer,
    )
    tracer.flush()
    assert result.get("final_report") is not None
    review_calls = sum(len(client.calls) for client in ScriptedAsyncOpenAI.instances)
    assert review_calls == 3
    assert result["final_report"].executive_summary.startswith("The services agreement")
    names = {run["name"] for run in client.runs.values()}
    assert "Contract Analysis" in names
    assert SPAN_DOCUMENT_INGESTION in names
    assert "Initialize Review" in names
    assert SPAN_REVIEW_AGENT in names
    model_runs = client.by_name(SPAN_MODEL_CALL)
    assert len(model_runs) == review_calls
    assert SPAN_TOOL_EXECUTION in names or SPAN_PAGE_LOOKUP in names
    assert "Validate Review" in names
    assert SPAN_CITATION_VALIDATION in names
    assert SPAN_RULE_COVERAGE in names
    assert SPAN_REPORT_GENERATION in names
    assert "ChatOpenAI" not in names
    assert "Financial Agent" not in names
    run_ids = [run["id"] for run in client.runs.values()]
    assert len(run_ids) == len(set(run_ids))
    assert len(client.by_name("Contract Analysis")) == 1
    assert len(model_runs) == len({run["id"] for run in model_runs})
    assert len(client.by_name(SPAN_REPORT_GENERATION)) == 1
    assert len(client.by_name("Risk Aggregation")) == 1
    assert len(client.by_name(SPAN_CITATION_VALIDATION)) == 1
    assert len(client.by_name(SPAN_RULE_COVERAGE)) == 1
    by_id = {run["id"]: run for run in client.runs.values()}
    for run in client.runs.values():
        parent = by_id.get(run.get("parent_run_id"))
        if parent is not None:
            assert parent["name"] != run["name"]

    review_runs = client.by_name(SPAN_REVIEW_AGENT)
    assert len(review_runs) >= 2
    iterations = {run["metadata"].get("iteration") or run["metadata"].get("agent_iteration") for run in review_runs}
    assert 1 in iterations and 2 in iterations
    for run in model_runs:
        assert run["metadata"].get("analysis_id") == "prod_trace"
        assert run["metadata"].get("iteration") in {1, 2, None}
        assert run["metadata"].get("latency_ms", 0) > 0
        assert run["run_type"] == "llm"
        meta = run["metadata"]
        assert meta.get("input_tokens") in {20, 30, 8}
        assert meta.get("output_tokens") in {5, 10, 4}
        assert meta.get("total_tokens") in {25, 40, 12}
        assert meta.get("cached_input_tokens") in {4, 6, 1}
        assert meta.get("reasoning_tokens") in {1, 2, 0}
        usage = run.get("usage_metadata") or {}
        if usage:
            assert usage.get("input_tokens") in {20, 30, 8}
            assert usage.get("total_tokens") in {25, 40, 12}

    tool_runs = [
        run
        for run in client.runs.values()
        if run["name"] in {SPAN_TOOL_EXECUTION, SPAN_PAGE_LOOKUP}
    ]
    assert tool_runs
    metrics = result["execution_metrics"]
    assert metrics.llm_calls == 3
    assert metrics.review_iterations == 2
    assert metrics.input_tokens == 58
    assert metrics.output_tokens == 19
    assert metrics.input_tokens + metrics.output_tokens == 77
    snapshot_cached = (result.get("observability_context") or {})
    from contract_analysis.observability.snapshot import snapshot_from_context

    snapshot = snapshot_from_context(snapshot_cached)
    assert snapshot.cached_input_tokens == 11
    assert snapshot.reasoning_tokens == 3
    assert snapshot.total_tokens == 77
    serialized = client.serialized()
    root = client.one("Contract Analysis")
    assert root["metadata"].get("trace_content_mode") == "metadata"
    for marker in SECRET_MARKERS:
        assert marker not in serialized
    for run in model_runs:
        assert "messages" not in (run.get("inputs") or {})
    log_text = (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    assert "sk-test-production-trace" not in log_text
    assert PAGE_QUOTE not in log_text


@pytest.mark.asyncio
async def test_production_model_resume_preserves_trace_correlation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_pt_fake_test_key_0000")
    _install_client(monkeypatch, [_json_turn(_human_payload())])
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    paused = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="prod_resume",
        interactive=True,
        tracer=tracer,
    )
    tracer.flush()
    names = {run["name"] for run in client.runs.values()}
    assert SPAN_HUMAN_REVIEW_PREPARATION in names or SPAN_HUMAN_REVIEW_INTERRUPT in names
    assert "Human Review" in names or SPAN_HUMAN_REVIEW_PREPARATION in names
    previous = dict(paused.get("observability_context") or {})
    items = list((paused.get("human_review_items") or {}).values())
    assert items
    _install_client(monkeypatch, [_json_turn(complete_review_payload()), _summary_turn()])
    client2 = FakeLangSmithClient()
    tracer2 = make_tracer(client2)
    resumed = await resume_review(
        "prod_resume",
        [
            {
                "review_id": items[0].review_id,
                "decision_type": "LEAVE_UNRESOLVED",
                "justification": "Leave open.",
                "reviewer": "reviewer-prod",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        interactive=False,
        tracer=tracer2,
    )
    tracer2.flush()
    assert resumed.get("final_report") is not None
    continuation_names = {run["name"] for run in client2.runs.values()}
    assert "Contract Analysis Continuation" in continuation_names or "Contract Analysis" in continuation_names
    if previous.get("root_trace_id") and client2.by_name("Contract Analysis Continuation"):
        continuation = client2.one("Contract Analysis Continuation")
        assert continuation["metadata"].get("continuation_of_trace_id") == previous.get("root_trace_id")
    model_runs = client2.by_name(SPAN_MODEL_CALL)
    for run in model_runs:
        assert run["metadata"].get("analysis_id") == "prod_resume"
    serialized = client2.serialized()
    assert "reviewer-prod" not in serialized
    assert LIABILITY_QUOTE not in serialized
    first_model_runs = client.by_name(SPAN_MODEL_CALL)
    assert first_model_runs
    assert first_model_runs[0]["metadata"].get("analysis_id") == "prod_resume"


@pytest.mark.asyncio
async def test_explicit_content_tracing_includes_contract_text_without_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    _install_client(monkeypatch, [_json_turn(complete_review_payload()), _summary_turn()])
    client = FakeLangSmithClient()
    tracer = make_tracer(client, content=True)
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="prod_content",
        interactive=False,
        tracer=tracer,
    )
    tracer.flush()
    serialized = client.serialized()
    root = client.one("Contract Analysis")
    assert root["metadata"].get("trace_content_mode") == "full"
    assert "Northbridge Analytics LLC" in serialized or PAGE_QUOTE in serialized
    assert "sk-test-production-trace" not in serialized
    assert "lsv2_pt_fake_test_key_0000" not in serialized
    assert client.by_name(SPAN_MODEL_CALL)
