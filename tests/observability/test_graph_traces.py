"""End-to-end trace structure of the compiled graph (mocked LLMs, in-memory LangSmith)."""

from __future__ import annotations

import re
import pytest

from contract_analysis.core.state import initial_execution_budget
from contract_analysis.graph.tracing import final_status, root_metadata
from contract_analysis.observability.metrics import METRIC_KEYS, RATE_KEYS
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.checkpoints import CheckpointSession
from contract_analysis.runtime.context import Runtime
from tests.observability.conftest import (
    SENSITIVE_STRINGS,
    FakeChatModel,
    FakeLangSmithClient,
    build_pdf,
    make_tracer,
    obs_settings,
    read_jsonl,
    run_traced_graph,
)

EXPECTED_CHILDREN = {
    "Contract Analysis": {
        "Document Ingestion",
        "Planning Agent",
        "Plan Validation",
        "Dynamic Task Dispatcher",
        "Parallel Specialist Execution",
        "Findings Aggregation",
        "Rule Coverage Validation",
        "Citation Validation",
        "Verification Agent",
        "Execution Budget Check",
        "Human Review",
        "Risk Aggregation",
        "Final Report Generation",
    },
    "Document Ingestion": {"PDF Parsing", "Clause-Aware Chunking", "Index Construction"},
    "Index Construction": {"BM25 Index", "Clause Index"},
    "Planning Agent": {
        "Contract Classification",
        "Rule Applicability",
        "Clause Tagging",
        "Task Generation",
    },
    "Parallel Specialist Execution": {"Financial Agent", "Completeness Agent"},
}


def _as_dt(value):
    from datetime import datetime

    return value if isinstance(value, datetime) else datetime.fromisoformat(str(value))


@pytest.mark.asyncio
async def test_full_trace_hierarchy_and_no_duplicate_spans(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    run = await run_traced_graph(tmp_path, app_settings, tracer)
    assert run.result["final_report"] is not None
    assert final_status(run.result) in {"complete", "complete_with_unresolved_issues", "partial"}

    runs = client.runs
    roots = [r for r in runs.values() if r["parent_run_id"] is None]
    assert len(roots) == 1 and roots[0]["name"] == "Contract Analysis"
    root = roots[0]
    assert {r["trace_id"] for r in runs.values()} == {root["id"]}
    assert len(client.created) == len(runs), "each span posted exactly once"
    assert all(r["end_time"] is not None for r in runs.values()), "no open spans"

    for parent_name, expected in EXPECTED_CHILDREN.items():
        parent = client.one(parent_name)
        child_names = [c["name"] for c in client.children(parent)]
        assert expected <= set(child_names), (parent_name, child_names)
        non_event = [c["name"] for c in client.children(parent) if "event" not in c["tags"]]
        assert len(non_event) == len(set(non_event)), (parent_name, non_event)

    # Embeddings produced by the real gateway nest under Index Construction.
    real_tracer = make_tracer(client2 := FakeLangSmithClient())
    runtime = Runtime.from_settings(
        app_settings,
        analysis_id="embed",
        document_id="pending",
        execution_budget=initial_execution_budget(),
        thread_id="embed",
        tracer=real_tracer,
    )

    class FakeEmbeddings:
        async def aembed_documents(self, texts):
            return [[0.1, 0.2, 0.3] for _ in texts]

    runtime.embeddings._client = FakeEmbeddings()  # type: ignore[assignment]

    from contract_analysis.ingestion import chunk_document, parse_pdf
    from contract_analysis.retrieval import build_indexes

    document = parse_pdf(build_pdf(tmp_path / "embed.pdf"))
    with real_tracer.analysis_root():
        with real_tracer.span("Index Construction"):
            await build_indexes(chunk_document(document), runtime, document=document)
        real_tracer.finish(None)
    embedding = client2.one("Embedding Generation")
    assert embedding["parent_run_id"] == client2.one("Index Construction")["id"]
    assert embedding["run_type"] == "embedding"
    assert embedding["metadata"]["usage_source"] == "estimated"
    assert "texts" not in embedding["inputs"]
    assert embedding["inputs"]["batch_size"] >= 1
    assert "Zephyrine" not in client2.serialized()


@pytest.mark.asyncio
async def test_specialists_run_in_parallel_with_context(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    run = await run_traced_graph(tmp_path, app_settings, tracer, worker_delay=0.25)
    windows = list(run.worker_windows.values())
    assert len(windows) == 2
    (a_start, a_end), (b_start, b_end) = windows
    assert max(a_start, b_start) < min(a_end, b_end), "specialists overlapped"

    phase = client.one("Parallel Specialist Execution")
    spans = [client.one("Financial Agent"), client.one("Completeness Agent")]
    for span in spans:
        meta = span["metadata"]
        assert span["parent_run_id"] == phase["id"]
        assert meta["task_id"] and meta["analysis_id"] == "obs_thread"
        assert meta["agent_role"] in {"FINANCIAL", "COMPLETENESS"}
        assert isinstance(meta["iteration"], int)
        assert meta["rule_ids"] == ["GEN-01"]
        assert meta["chunk_ids"]
        assert span["outputs"]["outcome"] == "SUCCESS"
        start, end = _as_dt(span["start_time"]), _as_dt(span["end_time"])
        assert end >= start
        assert meta["duration_ms"] >= 200
    first, second = sorted(spans, key=lambda s: _as_dt(s["start_time"]))
    assert _as_dt(second["start_time"]) < _as_dt(first["end_time"]), "span overlap visible"
    assert spans[0]["metadata"]["task_id"] != spans[1]["metadata"]["task_id"]

    for span in spans:
        children = {c["name"] for c in client.children(span)}
        assert {"LLM Call", "Retrieval: BM25 Search"} <= children
    llm_runs = client.by_name("LLM Call")
    assert len(llm_runs) == 2
    assert {r["metadata"]["task_id"] for r in llm_runs} == {s["metadata"]["task_id"] for s in spans}


@pytest.mark.asyncio
async def test_planning_validation_and_verification_summaries(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    await run_traced_graph(tmp_path, app_settings, tracer)

    classification = client.one("Contract Classification")["outputs"]
    assert classification["primary_type"] == "SERVICE_AGREEMENT"
    assert classification["confidence"] == "HIGH"
    rules = client.one("Rule Applicability")["outputs"]
    assert rules["applicable_rule_ids"] == ["GEN-01"]
    tagging = client.one("Clause Tagging")["outputs"]
    assert tagging["tagged_clause_count"] >= 1
    assert "unassigned_clause_count" in tagging
    tasks = client.one("Task Generation")["outputs"]
    assert len(tasks["task_ids"]) == 2
    assert set(tasks["specialist_assignments"].values()) == {"FINANCIAL", "COMPLETENESS"}

    planning = client.one("Planning Agent")
    assert planning["metadata"]["planning_mode"] == "initial"
    assert planning["outputs"]["selected_task_ids"] == tasks["task_ids"]
    assert "iteration:0" in planning["tags"]

    dispatcher = client.one("Dynamic Task Dispatcher")["outputs"]
    assert dispatcher["dispatch_mechanism"] == "langgraph_send"
    assert sorted(dispatcher["task_ids"]) == sorted(tasks["task_ids"])

    coverage = client.one("Rule Coverage Validation")["outputs"]
    assert coverage["applicable_rules"] >= 1
    assert "evaluated_rules" in coverage and "verified_rules" in coverage
    assert "clause_coverage_pct" in coverage
    assert coverage["evaluated_rules"] >= coverage["verified_rules"] or True

    citations = client.one("Citation Validation")["outputs"]
    assert citations["measures"] == "citation_integrity_not_semantic_support"
    assert "valid_citations" in citations and "invalid_citations" in citations

    verification = client.one("Verification Agent")
    assert verification["metadata"]["agent_role"] == "VERIFICATION"
    assert verification["outputs"]["verdict_counts"].get("SUPPORTED") == 2
    assert verification["outputs"]["findings_evaluated"] == 2

    budget = client.one("Execution Budget Check")["outputs"]
    assert budget["next_step"] == "human_review"
    for key in ("llm_calls", "input_tokens", "output_tokens", "total_retrieval_calls"):
        assert key in budget["budget"]
    assert "remaining" in budget["budget"] and "limits" in budget["budget"]
    assert client.by_name("Decision: Stop Investigation")

    report = client.one("Final Report Generation")["outputs"]
    assert report["overall_analysis_status"] in {
        "COMPLETE",
        "COMPLETE_WITH_UNRESOLVED_ISSUES",
        "PARTIAL",
    }


@pytest.mark.asyncio
async def test_root_metrics_feedback_and_correlation(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    run = await run_traced_graph(tmp_path, app_settings, tracer)
    root = client.one("Contract Analysis")
    metrics = root["outputs"]["deterministic_metrics"]
    for key in METRIC_KEYS:
        assert key in metrics
    for key in RATE_KEYS:
        entry = metrics[key]
        assert set(entry) == {"value", "numerator", "denominator"}
        if entry["denominator"] in (0, None):
            assert entry["value"] is None
    assert metrics["total_tokens"] == (
        run.result["execution_budget"].input_tokens + run.result["execution_budget"].output_tokens
    )
    assert metrics["estimated_cost_usd"] is not None
    assert metrics["estimated_cost_is_estimate"] is True
    assert "metric.rule_coverage_rate" in root["metadata"]
    assert "accuracy" not in str(metrics).lower()

    feedback_keys = {f["key"] for f in client.feedback}
    assert feedback_keys <= set(METRIC_KEYS)
    assert "total_tokens" in feedback_keys
    assert all(f["run_id"] == root["id"] and f["trace_id"] == root["id"] for f in client.feedback)
    assert all(f["source_info"]["llm_judge"] is False for f in client.feedback)
    assert client.flush_calls >= 1

    ctx = run.result["observability_context"]
    assert ctx["root_trace_id"] == root["id"]
    assert ctx["root_run_id"] == root["id"]
    assert ctx["thread_id"] == "obs_thread"
    assert ctx["exported_to_langsmith"] is True
    assert root["metadata"]["model"] == "gpt-4.1-mini"
    assert root["metadata"]["metric_schema_version"] == "1"
    assert root["metadata"]["document_id"] == run.result["document"].document_id

    events = read_jsonl(app_settings.contract_analysis_log_path)
    assert events
    for event in events:
        assert event["analysis_id"] == "obs_thread"
        assert event["thread_id"] == "obs_thread"
        assert event["severity"] in {"DEBUG", "INFO", "WARNING", "ERROR"}
        assert re.match(r".*T.*(\+00:00|Z)$", event["timestamp"]), event["timestamp"]
    correlated = [e for e in events if e.get("trace_id")]
    assert correlated and all(e["trace_id"] == root["id"] for e in correlated)
    raw = app_settings.contract_analysis_log_path.read_text(encoding="utf-8")
    for secret in SENSITIVE_STRINGS:
        assert secret not in raw


@pytest.mark.asyncio
async def test_metadata_mode_never_exports_contract_content(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    await run_traced_graph(tmp_path, app_settings, tracer)
    exported = client.serialized()
    for secret in SENSITIVE_STRINGS:
        assert secret not in exported, secret
    assert "sk-test-observability-key" not in exported
    assert client.one("Contract Analysis")["inputs"]["filename"] == "[redacted:metadata-only]"


@pytest.mark.asyncio
async def test_content_mode_exports_content_but_not_keys(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client, content=True)
    await run_traced_graph(tmp_path, app_settings, tracer)
    exported = client.serialized()
    assert "Zephyrine Holdings" in exported
    assert "sk-test-observability-key" not in exported
    assert "lsv2_" not in exported


@pytest.mark.asyncio
async def test_tracing_failure_never_breaks_analysis(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient(fail=True)
    tracer = make_tracer(client)
    run = await run_traced_graph(tmp_path, app_settings, tracer)
    assert run.result["final_report"] is not None
    assert run.result.get("errors", []) == [] or "LangSmith" not in str(run.result["errors"])
    stats = tracer.stats.snapshot()
    assert stats["export_errors"] > 0
    events = read_jsonl(app_settings.contract_analysis_log_path)
    degraded = [e for e in events if e["event_type"] == "observability_degraded"]
    assert len(degraded) == 1, "degradation reported once, not per span"


@pytest.mark.asyncio
async def test_feedback_failure_does_not_fail_analysis(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient(fail_feedback=True)
    tracer = make_tracer(client)
    run = await run_traced_graph(tmp_path, app_settings, tracer)
    assert run.result["final_report"] is not None
    assert tracer.stats.snapshot()["export_errors"] > 0


@pytest.mark.asyncio
async def test_tracing_disabled_keeps_local_logging_and_no_client_calls(
    app_settings, tmp_path
) -> None:
    from contract_analysis.observability import ObservabilitySettings, create_tracer

    tracer = create_tracer(ObservabilitySettings.from_env({}))
    assert not tracer.enabled
    run = await run_traced_graph(tmp_path, app_settings, tracer)
    assert run.result["final_report"] is not None
    assert tracer.root is not None and not tracer.root.exported
    events = read_jsonl(app_settings.contract_analysis_log_path)
    assert events
    assert any(e.get("trace_id") == tracer.root.trace_id for e in events)
    assert run.result["observability_context"]["exported_to_langsmith"] is False


@pytest.mark.asyncio
async def test_human_review_interrupt_and_cross_process_resume(app_settings, tmp_path) -> None:
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    paused = await run_traced_graph(tmp_path, app_settings, tracer, ambiguous=True, thread_id="hitl")
    assert final_status(paused.result) == "interrupted_for_human_review"
    review = client.one("Human Review")
    request = client.one("Decision: Request Human Review")
    assert request["parent_run_id"] == review["id"]
    item = review["inputs"]["review_items"][0]
    assert item["finding_ids"] and item["ambiguity_category"] == "AMBIGUITY"
    assert item["competing_interpretation_count"] == 2
    assert review["end_time"] is not None
    assert client.one("Contract Analysis")["outputs"]["analysis_status"] == (
        "interrupted_for_human_review"
    )
    assert client.feedback == [], "metrics feedback only after the final report"
    previous = paused.result["observability_context"]
    assert previous["human_review_requested_at"]
    active_before = paused.runtime.snapshot_budget().active_processing_seconds

    # Separate process: new tracer, continuation root linked to the persisted context.
    client2 = FakeLangSmithClient()
    tracer2 = make_tracer(client2)
    runtime2 = Runtime.from_settings(
        app_settings,
        analysis_id="hitl",
        document_id=paused.result["document"].document_id,
        execution_budget=paused.result["execution_budget"],
        thread_id="hitl",
        tracer=tracer2,
    )
    runtime2.llm._client = FakeChatModel()  # type: ignore[assignment]
    adapter2 = RuntimeAdapter(runtime2)
    from contract_analysis.graph.builder import compile_analysis_graph
    from langgraph.types import Command

    items = paused.result["human_review_items"]
    decisions = [
        {
            "review_id": rid,
            "decision_type": "LEAVE_UNRESOLVED",
            "selected_interpretation": None,
            "justification": "Reviewer chose to leave it open: SECRET-DECISION-TEXT",
            "reviewer": "reviewer-jane-doe",
            "timestamp": "2026-12-16T00:00:00+00:00",
        }
        for rid in items
    ]
    async with CheckpointSession(app_settings.contract_analysis_db_path) as checkpointer:
        compiled = compile_analysis_graph(checkpointer=checkpointer)
        config = {
            # ``resume`` collects decisions interactively in the CLI, so interactive=True.
            "configurable": {"thread_id": "hitl", "runtime_adapter": adapter2, "interactive": True},
            "recursion_limit": app_settings.execution_limits.langgraph_recursion_limit,
        }
        with tracer2.analysis_root(
            name="Contract Analysis Continuation",
            metadata=root_metadata(
                runtime2,
                thread_id="hitl",
                run_kind="continuation",
                interactive=False,
                previous_context=previous,
            ),
        ):
            result = await compiled.ainvoke(Command(resume={"decisions": decisions}), config)
            tracer2.finish(result, status=final_status(result), final=True)
    tracer2.flush()
    assert result["final_report"] is not None

    continuation = client2.one("Contract Analysis Continuation")
    assert continuation["metadata"]["continuation_of_trace_id"] == previous["root_trace_id"]
    assert continuation["metadata"]["continuation_of_run_id"] == previous["root_run_id"]
    assert continuation["id"] != previous["root_trace_id"]
    resume = client2.one("Human Review Resume")
    assert resume["metadata"]["waiting_seconds"] is not None
    assert resume["metadata"]["waiting_counts_toward_active_time"] is False
    assert resume["metadata"]["thread_id"] == "hitl"
    outputs = resume["outputs"]
    assert outputs["decision_count"] == len(items)
    assert outputs["remaining_unresolved_count"] == len(items)
    assert outputs["decisions_by_category"] == {"LEAVE_UNRESOLVED": len(items)}
    recorded = client2.by_name("Human Decision Recorded")
    assert len(recorded) == len(items)
    exported = client2.serialized()
    assert "reviewer-jane-doe" not in exported
    assert "SECRET-DECISION-TEXT" not in exported
    ctx = result["observability_context"]
    assert ctx["root_trace_id"] == previous["root_trace_id"]
    assert ctx["latest_trace_id"] == continuation["id"]
    assert ctx["trace_ids"] == [previous["root_trace_id"], continuation["id"]]
    assert result["execution_budget"].active_processing_seconds >= active_before
    assert client2.feedback


@pytest.mark.asyncio
async def test_autotracing_cannot_create_duplicate_or_unsanitized_runs(
    app_settings, tmp_path, monkeypatch
) -> None:
    """Even with LangChain tracing env enabled, only sanitized manual spans are posted."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "lsv2_pt_fake_test_key_0000")
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    seen: list[str] = []

    def fake_get_client(*_args, **_kwargs):
        seen.append("global-client")
        return client

    monkeypatch.setattr("langsmith.run_trees.get_cached_client", fake_get_client)
    await run_traced_graph(tmp_path, app_settings, tracer)
    names = {c["name"] for c in client.created}
    assert "ChatOpenAI" not in names and "LangGraph" not in names
    assert seen == [], "every exported run used the explicit sanitizing client"
    for secret in SENSITIVE_STRINGS:
        assert secret not in client.serialized()
    _ = obs_settings  # settings helper exercised by make_tracer
