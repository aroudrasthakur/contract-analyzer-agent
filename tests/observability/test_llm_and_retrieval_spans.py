"""LLM leaf spans (usage, retries, repair) and retrieval spans."""

from __future__ import annotations

from typing import Any

import pytest
from httpx import Request
from openai import APIConnectionError
from pydantic import BaseModel

from contract_analysis.core.models import SearchFilters
from contract_analysis.core.state import initial_execution_budget
from contract_analysis.ingestion import chunk_document, parse_pdf
from contract_analysis.observability import fingerprint
from contract_analysis.observability.cost import estimate_cost_usd
from contract_analysis.retrieval import build_indexes
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.context import Runtime
from tests.observability.conftest import (
    CLAUSE,
    FakeAIResponse,
    FakeChatModel,
    FakeLangSmithClient,
    build_pdf,
    llm_message,
    make_tracer,
    read_jsonl,
)


def _runtime(app_settings, tracer, thread_id: str = "llm_thread") -> Runtime:
    return Runtime.from_settings(
        app_settings,
        analysis_id=thread_id,
        document_id="pending",
        execution_budget=initial_execution_budget(),
        thread_id=thread_id,
        tracer=tracer,
    )


class _FlakyModel(FakeChatModel):
    async def ainvoke(self, messages: Any, config: Any = None) -> FakeAIResponse:
        self.calls += 1
        if self.calls == 1:
            raise APIConnectionError(request=Request("POST", "https://example.invalid"))
        return FakeAIResponse()


class _Ping(BaseModel):
    ok: bool


@pytest.mark.asyncio
async def test_llm_leaf_span_carries_provider_usage_once(app_settings, fake_client) -> None:
    tracer = make_tracer(fake_client)
    runtime = _runtime(app_settings, tracer)
    model = FakeChatModel()
    runtime.llm._client = model  # type: ignore[assignment]
    with tracer.analysis_root():
        with tracer.span("Financial Agent", metadata={"agent_role": "FINANCIAL", "task_id": "t1"}):
            await runtime.llm.invoke_chat(
                llm_message(), task_id="t1", agent_role="FINANCIAL", max_output_tokens=50
            )
        tracer.finish(None, status="completed")

    llm_runs = fake_client.by_name("LLM Call")
    assert len(llm_runs) == 1
    llm = llm_runs[0]
    meta = llm["metadata"]
    assert meta["model"] == "gpt-4.1-mini"
    assert meta["agent_role"] == "FINANCIAL"
    assert meta["task_id"] == "t1"
    assert meta["request_kind"] == "initial"
    assert meta["retry_count"] == 0
    assert meta["usage_source"] == "provider"
    assert meta["ttft_available"] is False
    assert meta["latency_ms"] >= 0
    assert meta["estimated_cost_usd"] == estimate_cost_usd(
        "gpt-4.1-mini-2025-04-14", input_tokens=11, output_tokens=7
    )
    assert meta["usage_metadata"]["input_tokens"] == 11
    assert meta["usage_metadata"]["output_tokens"] == 7
    with_usage = [
        r for r in fake_client.runs.values() if (r["metadata"] or {}).get("usage_metadata")
    ]
    assert [r["name"] for r in with_usage] == ["LLM Call"]
    assert "messages" not in str(llm["inputs"].get("messages", "")) or llm["inputs"]["messages"] == (
        "[redacted:metadata-only]"
    )
    assert CLAUSE not in fake_client.serialized()
    # Budget remains the deterministic authority; provider usage is reported separately.
    assert runtime.snapshot_budget().llm_calls == 1


@pytest.mark.asyncio
async def test_retry_requests_are_distinguishable(app_settings, fake_client, monkeypatch) -> None:
    tracer = make_tracer(fake_client)
    runtime = _runtime(app_settings, tracer)
    model = _FlakyModel()
    runtime.llm._client = model  # type: ignore[assignment]

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr("contract_analysis.runtime.llm_gateway.asyncio.sleep", no_sleep)
    with tracer.analysis_root():
        with tracer.span("Verification Agent", metadata={"agent_role": "VERIFICATION"}):
            await runtime.llm.invoke_chat(
                llm_message("hello"), task_id="verification", agent_role=None, max_output_tokens=20
            )
        tracer.finish(None, status="completed")
    runs = sorted(fake_client.by_name("LLM Call"), key=lambda r: r["metadata"]["attempt"])
    assert [r["metadata"]["request_kind"] for r in runs] == ["initial", "retry"]
    assert [r["metadata"]["retry_count"] for r in runs] == [0, 1]
    assert runs[0]["error"] == "connection"
    assert runs[0]["outputs"]["outcome"] == "retryable_error"
    assert runs[1]["error"] is None
    assert {r["parent_run_id"] for r in runs} == {fake_client.one("Verification Agent")["id"]}
    assert runs[0]["metadata"]["agent_role"] == "VERIFICATION"
    assert runtime.snapshot_budget().llm_calls == 2


@pytest.mark.asyncio
async def test_structured_validation_failure_and_repair_kind(app_settings, fake_client) -> None:
    tracer = make_tracer(fake_client)
    runtime = _runtime(app_settings, tracer)

    class _BadModel(FakeChatModel):
        async def ainvoke(self, messages: Any, config: Any = None) -> Any:
            from pydantic import ValidationError

            return _Ping.model_validate({"ok": "not-a-bool-and-more"})

    runtime.llm._client = _BadModel()  # type: ignore[assignment]
    with tracer.analysis_root():
        with tracer.span("Targeted Replanning", metadata={"planning_mode": "plan_correction"}):
            with pytest.raises(Exception):
                await runtime.llm.invoke_structured(
                    llm_message("plan"),
                    _Ping,
                    task_id="planning",
                    agent_role="PLANNING",
                    max_output_tokens=20,
                    request_kind="repair",
                )
        tracer.finish(None, status="completed")
    run = fake_client.one("Structured Output Generation")
    assert run["metadata"]["request_kind"] == "repair"
    assert run["metadata"]["structured_output_validation_failed"] is True
    assert run["error"] == "structured_output_validation"
    assert "not-a-bool" not in fake_client.serialized()


async def _retrieval_fixture(app_settings, tracer, tmp_path):
    pdf = build_pdf(tmp_path / "contract.pdf")
    document = parse_pdf(pdf)
    chunks = chunk_document(document)
    runtime = _runtime(app_settings, tracer, "retrieval_thread")

    class FakeEmbeddings:
        async def aembed_documents(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

    # Fake provider only; the real embedding gateway (budget, spans) still runs.
    runtime.embeddings._client = FakeEmbeddings()  # type: ignore[assignment]
    service = await build_indexes(chunks, runtime, document=document)
    adapter = RuntimeAdapter(runtime)
    adapter.set_retrieval(service)
    return adapter, chunks


@pytest.mark.asyncio
async def test_retrieval_spans_metadata_cache_and_repetition(
    app_settings, fake_client, tmp_path
) -> None:
    tracer = make_tracer(fake_client)
    with tracer.analysis_root():
        adapter, chunks = await _retrieval_fixture(app_settings, tracer, tmp_path)
        with tracer.span("Financial Agent", metadata={"agent_role": "FINANCIAL", "task_id": "t1"}):
            first = await adapter.keyword_search("fees invoice", 3, None, "t1")
            second = await adapter.keyword_search("fees invoice", 3, None, "t1")
            await adapter.semantic_search("parties", 2, SearchFilters(), "t1")
            await adapter.hybrid_search("due invoice", 2, None, "t1")
            section = chunks[0].section_id
            await adapter.lookup_clause(section, "t1")
            await adapter.get_chunk(chunks[0].chunk_id, "t1")
        tracer.finish(None, status="completed")
    assert [r.chunk.chunk_id for r in first] == [r.chunk.chunk_id for r in second]

    bm25 = fake_client.by_name("Retrieval: BM25 Search")
    assert len(bm25) == 2
    for run in bm25:
        meta = run["metadata"]
        assert meta["calling_agent"] == "FINANCIAL"
        assert meta["task_id"] == "t1"
        assert meta["retrieval_method"] == "keyword_search"
        assert meta["top_k"] == 3
        assert meta["query_fingerprint"] == fingerprint("fees invoice")
        assert run["inputs"]["query"] == "[redacted:metadata-only]"
    assert sorted(r["metadata"]["cache_hit"] for r in bm25) == [False, True]
    repeated = [r for r in bm25 if r["outputs"]["repeated_request"]]
    assert len(repeated) == 1
    fresh = [r for r in bm25 if not r["outputs"]["repeated_request"]][0]
    assert fresh["outputs"]["new_evidence_chunk_count"] == fresh["outputs"]["returned_count"]
    assert repeated[0]["outputs"]["new_evidence_chunk_count"] == 0
    assert fresh["outputs"]["scores"] and "score" in fresh["outputs"]["scores"][0]
    assert "total_remaining" in fresh["outputs"]["remaining_retrieval_budget"]
    assert "documents" not in fresh["outputs"]

    for name in (
        "Retrieval: Semantic Search",
        "Retrieval: Hybrid Search",
        "Retrieval: Clause Lookup",
        "Retrieval: Chunk Lookup",
    ):
        run = fake_client.one(name)
        assert run["run_type"] == "retriever"
        assert run["parent_run_id"] == fake_client.one("Financial Agent")["id"]
        assert run["outputs"]["outcome"] == "success"
    stats = tracer.stats.snapshot()
    assert stats["search_cache_hits"] == 1
    assert stats["search_calls"] == 4

    events = read_jsonl(app_settings.contract_analysis_log_path)
    retrieval_events = [e for e in events if e["event_type"].startswith("retrieval_")]
    assert retrieval_events
    assert all("fees invoice" not in str(e) for e in retrieval_events)
    assert any(e["event_type"] == "retrieval_cache_hit" for e in retrieval_events)


@pytest.mark.asyncio
async def test_content_mode_includes_query_and_excerpts(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client, content=True)
    with tracer.analysis_root():
        adapter, _chunks = await _retrieval_fixture(app_settings, tracer, tmp_path)
        adapter.runtime.llm._client = FakeChatModel()  # type: ignore[assignment]
        with tracer.span("Financial Agent", metadata={"agent_role": "FINANCIAL"}):
            await adapter.keyword_search("fees invoice", 3, None, "t1")
            await adapter.runtime.llm.invoke_chat(
                llm_message(), task_id="t1", agent_role="FINANCIAL", max_output_tokens=20
            )
        tracer.finish(None, status="completed")
    search = client.one("Retrieval: BM25 Search")
    assert search["inputs"]["query"] == "fees invoice"
    assert search["outputs"]["documents"]
    assert search["outputs"]["documents"][0]["page_content"]
    assert all(len(d["page_content"]) <= 500 for d in search["outputs"]["documents"])
    llm = client.one("LLM Call")
    assert llm["inputs"]["messages"][0]["content"] == CLAUSE
    assert "api_key" not in client.serialized()


@pytest.mark.asyncio
async def test_retrieval_guardrail_block_is_recorded(app_settings, fake_client, tmp_path) -> None:
    tracer = make_tracer(fake_client)
    with tracer.analysis_root():
        adapter, _chunks = await _retrieval_fixture(app_settings, tracer, tmp_path)
        limit = adapter.limits.max_retrieval_calls_per_task
        with tracer.span("Financial Agent", metadata={"agent_role": "FINANCIAL"}):
            for i in range(limit):
                await adapter.keyword_search(f"q{i}", 1, None, "task_limit")
            assert adapter.can_retrieve("task_limit") is False
        tracer.finish(None, status="completed")
    blocked = fake_client.by_name("Guardrail Blocked: retrieval_precheck")
    assert len(blocked) == 1
    assert blocked[0]["metadata"]["reason"] == "retrieval_per_task_limit"
    assert blocked[0]["metadata"]["blocked"] is True
    events = read_jsonl(app_settings.contract_analysis_log_path)
    guard = [e for e in events if e["event_type"] == "guardrail_blocked"]
    assert guard and guard[0]["severity"] == "WARNING"
    assert guard[0]["trace_id"] == tracer.root.trace_id
    assert tracer.stats.snapshot()["guardrail_events"]["retrieval_precheck"] == 1
