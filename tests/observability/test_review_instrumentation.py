"""Revised single-reviewer instrumentation: traces, correlation, metrics, privacy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from contract_analysis.core.models import ConversationMessage
from contract_analysis.core.state import initial_review_state
from contract_analysis.observability import (
    ObservabilitySettings,
    ReviewInstrumentation,
    create_tracer,
    snapshot_from_context,
)
from contract_analysis.observability.cost import estimate_cost_usd
from contract_analysis.observability.instrument import (
    SPAN_CALCULATOR,
    SPAN_CITATION_VALIDATION,
    SPAN_EXACT_TEXT_LOOKUP,
    SPAN_MODEL_CALL,
    SPAN_PAGE_LOOKUP,
    SPAN_REVIEW_AGENT,
    SPAN_RULE_COVERAGE,
)
from contract_analysis.observability.metrics import compute_review_metrics
from contract_analysis.observability.usage import usage_from_openai
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.llm_gateway import OpenAIReviewModel
from contract_analysis.validation.metrics import (
    citation_validation_metrics,
    review_coverage_metrics,
)
from tests.core.conftest import make_finding
from tests.observability.conftest import (
    CLAUSE,
    FakeLangSmithClient,
    make_tracer,
    read_jsonl,
)


SECRET_CLAUSE = CLAUSE


class _Usage:
    def __init__(
        self,
        *,
        prompt: int | None = 11,
        completion: int | None = 7,
        total: int | None = 18,
        cached: int | None = 4,
        reasoning: int | None = 2,
    ) -> None:
        self.prompt_tokens = prompt
        self.completion_tokens = completion
        self.total_tokens = total
        self.prompt_tokens_details = SimpleNamespace(cached_tokens=cached)
        self.completion_tokens_details = SimpleNamespace(reasoning_tokens=reasoning)


class _Message:
    def __init__(self, content: str = "", tool_calls: list[Any] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []


class _Choice:
    def __init__(self, message: _Message, finish_reason: str = "stop") -> None:
        self.message = message
        self.finish_reason = finish_reason


class FakeCompletion:
    def __init__(
        self,
        *,
        content: str = '{"findings":[]}',
        tool_calls: list[Any] | None = None,
        usage: _Usage | None = None,
        model: str = "gpt-4.1-mini",
    ) -> None:
        self.choices = [_Choice(_Message(content, tool_calls))]
        self.usage = usage if usage is not None else _Usage()
        self.model = model


def _responses_from_completion(completion: FakeCompletion) -> SimpleNamespace:
    message = completion.choices[0].message
    content = getattr(message, "content", "") or ""
    output = []
    if content:
        output.append(
            SimpleNamespace(
                type="message",
                content=[SimpleNamespace(type="output_text", text=content)],
            )
        )
    usage = completion.usage
    mapped_usage = None
    if usage is not None:
        mapped_usage = SimpleNamespace(
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            input_tokens_details=SimpleNamespace(
                cached_tokens=getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None)
            ),
            output_tokens_details=SimpleNamespace(
                reasoning_tokens=getattr(
                    getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None
                )
            ),
        )
    finish = completion.choices[0].finish_reason
    status = "incomplete" if finish in {"length", "content_filter"} else "completed"
    return SimpleNamespace(
        output=output,
        output_text=content,
        status=status,
        incomplete_details=SimpleNamespace(reason=finish) if status == "incomplete" else None,
        usage=mapped_usage,
        model=completion.model,
    )


class FakeOpenAIClient:
    def __init__(self, completion: FakeCompletion | None = None, error: Exception | None = None) -> None:
        self.completion = completion or FakeCompletion()
        self.error = error
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)
        self.responses = SimpleNamespace(create=self.create)

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        if "input" in kwargs:
            return _responses_from_completion(self.completion)
        return self.completion


def _logger(tmp_path: Path) -> JsonlEventLogger:
    return JsonlEventLogger(tmp_path / "trace.jsonl", analysis_id="rev", thread_id="rev")


def test_usage_from_openai_keeps_unknown_tokens_null() -> None:
    usage = usage_from_openai(None)
    assert usage.input_tokens is None
    assert usage.output_tokens is None
    assert usage.available is False
    captured = usage_from_openai(_Usage(cached=3, reasoning=1))
    assert captured.cached_input_tokens == 3
    assert captured.reasoning_tokens == 1
    assert captured.input_tokens == 11
    assert captured.total_tokens == 18


def test_cached_tokens_are_not_double_counted_in_cost() -> None:
    full = estimate_cost_usd("gpt-4.1-mini", input_tokens=1000, output_tokens=0)
    cached = estimate_cost_usd(
        "gpt-4.1-mini", input_tokens=1000, output_tokens=0, cached_input_tokens=1000
    )
    mixed = estimate_cost_usd(
        "gpt-4.1-mini", input_tokens=1000, output_tokens=0, cached_input_tokens=400
    )
    assert full == round(1000 * 0.40 / 1_000_000, 8)
    assert cached == round(1000 * 0.10 / 1_000_000, 8)
    assert mixed == round((600 * 0.40 + 400 * 0.10) / 1_000_000, 8)
    assert estimate_cost_usd("unknown-model", input_tokens=10, output_tokens=2) is None


@pytest.mark.asyncio
async def test_openai_review_model_records_provider_usage(app_settings, fake_client, tmp_path) -> None:
    tracer = make_tracer(fake_client)
    logger = _logger(tmp_path)
    inst = ReviewInstrumentation(tracer, logger=logger)
    inst.start_correlation(
        analysis_id="rev",
        thread_id="rev",
        document_hash="ab" * 32,
        model=app_settings.contract_analysis_model,
        rulebook_version="general-27",
        recursion_limit=50,
    )
    client = FakeOpenAIClient()
    model = OpenAIReviewModel(
        app_settings, logger=logger, instrumentation=inst, client=client
    )
    with inst.analysis_execution():
        with inst.review_agent(1):
            turn = await model.complete(
                [ConversationMessage(role="user", content=SECRET_CLAUSE)],
                model=app_settings.contract_analysis_model,
            )
        ctx = inst.finish(status="completed")
    assert turn.tool_calls == []
    assert client.calls[0]["model"] == app_settings.contract_analysis_model
    snapshot = snapshot_from_context(ctx)
    assert snapshot.llm_requests == 1
    assert snapshot.input_tokens == 11
    assert snapshot.output_tokens == 7
    assert snapshot.total_tokens == 18
    assert snapshot.cached_input_tokens == 4
    assert snapshot.reasoning_tokens == 2
    assert snapshot.review_agent_iterations == 1
    assert snapshot.estimated_cost_usd is not None
    model_runs = fake_client.by_name(SPAN_MODEL_CALL)
    assert len(model_runs) == 1
    meta = model_runs[0]["metadata"]
    assert meta["model"] == app_settings.contract_analysis_model
    assert meta["request_purpose"] == "review_agent"
    assert meta["cached_input_tokens"] == 4
    assert meta["reasoning_tokens"] == 2
    assert SECRET_CLAUSE not in fake_client.serialized()
    events = read_jsonl(tmp_path / "trace.jsonl")
    completed = [e for e in events if e["event_type"] == "llm_completed"]
    assert completed
    assert completed[0]["analysis_id"] == "rev"
    assert completed[0]["architecture_version"] == "2"
    assert SECRET_CLAUSE not in (tmp_path / "trace.jsonl").read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_missing_provider_usage_stays_unknown(app_settings, tmp_path) -> None:
    tracer = make_tracer()
    inst = ReviewInstrumentation(tracer, logger=_logger(tmp_path))
    inst.start_correlation(analysis_id="rev", thread_id="rev", model=app_settings.contract_analysis_model)
    client = FakeOpenAIClient(FakeCompletion(usage=_Usage(prompt=None, completion=None, total=None, cached=None, reasoning=None)))
    # Force usage object with None fields
    client.completion.usage = SimpleNamespace(
        prompt_tokens=None,
        completion_tokens=None,
        total_tokens=None,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )
    model = OpenAIReviewModel(app_settings, instrumentation=inst, client=client)
    with inst.analysis_execution():
        with inst.review_agent(1):
            await model.complete(
                [ConversationMessage(role="user", content="hello")],
                model=app_settings.contract_analysis_model,
            )
        ctx = inst.finish(status="completed")
    snapshot = snapshot_from_context(ctx)
    assert snapshot.tokens_unknown is True
    assert snapshot.input_tokens is None
    assert snapshot.output_tokens is None
    assert snapshot.total_tokens is None
    core = snapshot.to_execution_metrics()
    assert core.llm_calls == 1


@pytest.mark.asyncio
async def test_review_agent_iterations_are_distinguishable(fake_client) -> None:
    tracer = make_tracer(fake_client)
    inst = ReviewInstrumentation(tracer)
    inst.start_correlation(analysis_id="rev", thread_id="rev", model="gpt-4.1-mini")
    with inst.analysis_execution():
        with inst.review_agent(1):
            pass
        with inst.review_agent(2):
            pass
        inst.finish(status="completed")
    runs = fake_client.by_name(SPAN_REVIEW_AGENT)
    assert len(runs) == 2
    assert sorted(r["metadata"]["iteration"] for r in runs) == [1, 2]
    assert {r["name"] for r in runs} == {SPAN_REVIEW_AGENT}
    assert all(r["metadata"].get("logical_agent") == "review_agent" for r in runs)
    names = {r["name"] for r in fake_client.runs.values()}
    assert "Financial Agent" not in names
    assert "Verification Agent" not in names


@pytest.mark.asyncio
async def test_tool_spans_cover_calculator_page_and_text_lookup(fake_client, tmp_path) -> None:
    tracer = make_tracer(fake_client)
    logger = _logger(tmp_path)
    inst = ReviewInstrumentation(tracer, logger=logger)
    inst.start_correlation(analysis_id="rev", thread_id="rev")
    with inst.analysis_execution():
        with inst.review_agent(1):
            with inst.tool_execution(tool_name="calculate", tool_call_id="c1", iteration=1) as span:
                inst.record_tool_result(span, status="success")
            with inst.tool_execution(tool_name="lookup_page", tool_call_id="p1", iteration=1):
                pass
            with inst.tool_execution(
                tool_name="find_exact_text", tool_call_id="t1", iteration=1, finding_id="f1"
            ):
                pass
        ctx = inst.finish(status="completed")
    assert fake_client.one(SPAN_CALCULATOR)["metadata"]["tool_call_id"] == "c1"
    assert fake_client.one(SPAN_PAGE_LOOKUP)["run_type"] == "tool"
    text = fake_client.one(SPAN_EXACT_TEXT_LOOKUP)
    assert text["metadata"]["finding_id"] == "f1"
    snapshot = snapshot_from_context(ctx)
    assert snapshot.tool_calls == 3
    assert snapshot.calculator_calls == 1
    assert snapshot.page_lookups == 1
    assert snapshot.source_text_lookups == 1
    assert not any(name.startswith("Retrieval:") for name in {r["name"] for r in fake_client.runs.values()})


@pytest.mark.asyncio
async def test_validation_citation_separate_from_semantic(fake_client, sample_document) -> None:
    tracer = make_tracer(fake_client)
    inst = ReviewInstrumentation(tracer)
    inst.start_correlation(
        analysis_id="rev",
        thread_id="rev",
        document_hash=sample_document.document_id,
    )
    finding = make_finding("finding_gen01")
    state = initial_review_state(sample_document, analysis_id="rev")
    state["findings"] = {
        finding.finding_id: __import__(
            "contract_analysis.core.models", fromlist=["FindingRecord"]
        ).FindingRecord(
            finding_id=finding.finding_id,
            current_revision=1,
            current=finding,
            history=[],
        )
    }
    citations = citation_validation_metrics(state, duration_ms=1.5)
    coverage = review_coverage_metrics(state, duration_ms=2.0)
    with inst.analysis_execution():
        with inst.citation_validation() as span:
            inst.record_citation_validation(span, citations)
        with inst.rule_coverage_validation() as span:
            inst.record_rule_coverage(span, coverage)
        inst.record_semantic_review(supported=1, partially_supported=0, unsupported=0, ambiguous=0)
        ctx = inst.finish(status="completed")
    cite = fake_client.one(SPAN_CITATION_VALIDATION)["outputs"]
    assert cite["measures"] == "citation_integrity_not_semantic_support"
    assert "exact_matches" in cite
    cov = fake_client.one(SPAN_RULE_COVERAGE)["outputs"]
    assert "mandatory_rules" in cov
    assert "missing_rule_outcomes" in cov
    snapshot = snapshot_from_context(ctx)
    assert snapshot.citation_validation_passes == 1
    assert snapshot.rule_coverage_validation_passes == 1
    assert snapshot.supported_findings == 1


def test_metrics_survive_checkpoint_round_trip(sample_document) -> None:
    tracer = create_tracer(ObservabilitySettings.from_env({}))
    inst = ReviewInstrumentation(tracer)
    inst.start_correlation(
        analysis_id="rev",
        thread_id="rev",
        document_hash=sample_document.document_id,
        model="gpt-4.1-mini",
        rulebook_version="general-27",
        recursion_limit=50,
    )
    inst.collector.record_llm(
        success=True,
        retry=False,
        duration_seconds=0.2,
        input_tokens=10,
        output_tokens=4,
        total_tokens=14,
        cached_input_tokens=2,
        reasoning_tokens=0,
        cost_usd=0.001,
        model="gpt-4.1-mini",
    )
    inst.collector.record_review_iteration()
    ctx = inst.persist_context()
    encoded = json.loads(json.dumps(ctx))
    restored = ReviewInstrumentation.from_context(tracer, encoded)
    assert restored.collector.snapshot.llm_requests == 1
    assert restored.collector.snapshot.input_tokens == 10
    assert restored.correlation is not None
    assert restored.correlation.analysis_id == "rev"
    assert restored.correlation.document_hash == sample_document.document_id
    state = initial_review_state(sample_document, analysis_id="rev")
    state["observability_context"] = encoded
    state["execution_metrics"] = restored.core_metrics()
    metrics = compute_review_metrics(state)
    assert metrics["llm_requests"] == 1
    assert metrics["total_tokens"] == 14
    assert metrics["recursion_limit"] == 50


@pytest.mark.asyncio
async def test_human_review_closes_trace_and_resume_links_analysis(fake_client, tmp_path) -> None:
    logger = _logger(tmp_path)
    tracer = make_tracer(fake_client)
    inst = ReviewInstrumentation(tracer, logger=logger)
    inst.start_correlation(analysis_id="rev", thread_id="rev", model="gpt-4.1-mini")
    with inst.analysis_execution():
        with inst.human_review_interrupt():
            ctx = inst.conclude_for_human_review()
    assert fake_client.one("Contract Analysis")["end_time"] is not None
    assert ctx["human_review_requested_at"]
    previous = ctx
    client2 = FakeLangSmithClient()
    tracer2 = make_tracer(client2)
    inst2 = ReviewInstrumentation.from_context(tracer2, previous, logger=logger)
    inst2.start_correlation(
        analysis_id="rev",
        thread_id="rev",
        previous=previous,
        execution_status="in_progress",
    )
    waited = inst2.record_human_wait_from_context(previous)
    assert waited is not None and waited >= 0
    with inst2.analysis_execution(continuation=True, previous_context=previous):
        with inst2.human_decision_recording():
            pass
        resumed = inst2.finish(status="completed")
    continuation = client2.one("Contract Analysis Continuation")
    assert continuation["metadata"]["continuation_of_trace_id"] == previous["root_trace_id"]
    assert continuation["id"] != previous["root_trace_id"]
    assert resumed["root_trace_id"] == previous["root_trace_id"]
    assert continuation["id"] in resumed["trace_ids"]
    snapshot = snapshot_from_context(resumed)
    assert snapshot.human_waiting_seconds >= 0
    assert snapshot.llm_requests == snapshot_from_context(previous).llm_requests


@pytest.mark.asyncio
async def test_disabled_tracing_still_collects_local_metrics(tmp_path) -> None:
    tracer = create_tracer(ObservabilitySettings.from_env({"LANGSMITH_TRACING": "false"}))
    assert not tracer.enabled
    logger = _logger(tmp_path)
    inst = ReviewInstrumentation(tracer, logger=logger)
    inst.start_correlation(analysis_id="rev", thread_id="rev")
    with inst.analysis_execution():
        with inst.document_ingestion():
            pass
        ctx = inst.finish(status="completed")
    assert tracer.root is not None and not tracer.root.exported
    snapshot = snapshot_from_context(ctx)
    assert snapshot.langgraph_node_executions >= 1
    events = read_jsonl(tmp_path / "trace.jsonl")
    assert events
    assert any(e.get("trace_id") == tracer.root.trace_id for e in events)


@pytest.mark.asyncio
async def test_tracing_failure_does_not_stop_metrics(tmp_path) -> None:
    client = FakeLangSmithClient(fail=True)
    tracer = make_tracer(client)
    inst = ReviewInstrumentation(tracer, logger=_logger(tmp_path))
    inst.start_correlation(analysis_id="rev", thread_id="rev")
    with inst.analysis_execution():
        with inst.report_generation():
            pass
        ctx = inst.finish(status="completed")
    snapshot = snapshot_from_context(ctx)
    assert snapshot.langgraph_node_executions >= 1
    assert tracer.stats.snapshot()["export_errors"] > 0
    events = read_jsonl(tmp_path / "trace.jsonl")
    assert any(e["event_type"] == "observability_degraded" for e in events)


@pytest.mark.asyncio
async def test_configured_model_cannot_be_silently_replaced(app_settings) -> None:
    model = OpenAIReviewModel(app_settings, client=FakeOpenAIClient())
    with pytest.raises(Exception):
        await model.complete(
            [ConversationMessage(role="user", content="hello")],
            model="gpt-4o",
        )


def test_metadata_mode_redacts_graph_state_and_tool_results() -> None:
    from contract_analysis.observability.privacy import sanitize_payload

    clean = sanitize_payload(
        {
            "graph_state": {"document": SECRET_CLAUSE},
            "tool_results": [{"content": SECRET_CLAUSE}],
            "page_text": SECRET_CLAUSE,
            "finding_id": "f1",
        },
        content_mode=False,
    )
    assert clean["graph_state"] == "[redacted:metadata-only]"
    assert clean["tool_results"] == "[redacted:metadata-only]"
    assert clean["page_text"] == "[redacted:metadata-only]"
    assert clean["finding_id"] == "f1"
    assert SECRET_CLAUSE not in str(clean)
