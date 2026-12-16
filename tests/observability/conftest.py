"""Observability fixtures: an in-memory LangSmith client (no network) and a graph harness."""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

import pymupdf
import pytest
from langchain_core.messages import HumanMessage

from contract_analysis.core.config import Settings
from contract_analysis.core.models import (
    ChunkTag,
    Confidence,
    ContractClassification,
    ContractType,
    FindingStatus,
    RuleAssignment,
    Severity,
    SpecialistRole,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.state import initial_execution_budget
from contract_analysis.graph.builder import compile_analysis_graph
from contract_analysis.graph.tracing import final_status, root_metadata
from contract_analysis.observability import AnalysisTracer, ObservabilitySettings, create_tracer
from contract_analysis.planning.schemas import PlanDraft, TaskDraft
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.checkpoints import CheckpointSession
from contract_analysis.runtime.context import Runtime
from tests.core.conftest import make_finding

PARTY_A = "Zephyrine Holdings"
PARTY_B = "Quillmoor Logistics"
AMOUNT = "$48,215.37"
CLAUSE = (
    f"1. Parties. {PARTY_A} and {PARTY_B} enter this Services Agreement. "
    f"Fees of {AMOUNT} shall be due within thirty (30) days of invoice."
)
SENSITIVE_STRINGS = (PARTY_A, PARTY_B, AMOUNT, "48,215", "thirty (30) days of invoice")


class FakeLangSmithClient:
    """Records ``create_run`` / ``update_run`` / ``create_feedback`` calls in memory."""

    def __init__(self, *, fail: bool = False, fail_feedback: bool = False) -> None:
        self.fail = fail
        self.fail_feedback = fail_feedback
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []
        self.feedback: list[dict[str, Any]] = []
        self.flush_calls = 0
        self._lock = threading.Lock()

    def create_run(self, **kwargs: Any) -> None:
        if self.fail:
            raise ConnectionError("simulated LangSmith outage")
        with self._lock:
            self.created.append(copy.deepcopy(kwargs))

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        if self.fail:
            raise ConnectionError("simulated LangSmith outage")
        with self._lock:
            self.updated.append(copy.deepcopy({"run_id": run_id, **kwargs}))

    def create_feedback(self, **kwargs: Any) -> None:
        if self.fail or self.fail_feedback:
            raise ConnectionError("simulated LangSmith outage")
        with self._lock:
            self.feedback.append(copy.deepcopy(kwargs))

    def flush(self, timeout: float | None = None) -> None:
        self.flush_calls += 1

    # ---------------------------------------------------------------- queries
    @property
    def runs(self) -> dict[str, dict[str, Any]]:
        """Merged view keyed by run id (create + final update)."""
        merged: dict[str, dict[str, Any]] = {}
        for created in self.created:
            run_id = str(created["id"])
            merged[run_id] = {
                "id": run_id,
                "name": created["name"],
                "run_type": created.get("run_type"),
                "parent_run_id": str(created["parent_run_id"]) if created.get("parent_run_id") else None,
                "trace_id": str(created["trace_id"]),
                "inputs": created.get("inputs") or {},
                "outputs": {},
                "metadata": dict((created.get("extra") or {}).get("metadata") or {}),
                "tags": list(created.get("tags") or []),
                "start_time": created.get("start_time"),
                "end_time": None,
                "error": None,
                "updates": 0,
            }
        for update in self.updated:
            run = merged.setdefault(str(update["run_id"]), {"id": str(update["run_id"]), "metadata": {}})
            run["updates"] = run.get("updates", 0) + 1
            run["outputs"] = update.get("outputs") or {}
            run["end_time"] = update.get("end_time")
            run["error"] = update.get("error")
            run["status"] = update.get("status")
            run["metadata"].update((update.get("extra") or {}).get("metadata") or {})
        return merged

    def by_name(self, name: str) -> list[dict[str, Any]]:
        return [r for r in self.runs.values() if r.get("name") == name]

    def one(self, name: str) -> dict[str, Any]:
        found = self.by_name(name)
        assert len(found) == 1, (name, len(found), sorted({r["name"] for r in self.runs.values()}))
        return found[0]

    def children(self, run: dict[str, Any]) -> list[dict[str, Any]]:
        return [r for r in self.runs.values() if r.get("parent_run_id") == run["id"]]

    def serialized(self) -> str:
        return json.dumps(
            {"created": self.created, "updated": self.updated, "feedback": self.feedback},
            default=str,
        )


def obs_settings(
    *, enabled: bool = True, content: bool = False, api_key: str = "lsv2_pt_fake_test_key_0000"
) -> ObservabilitySettings:
    return ObservabilitySettings.from_env(
        {
            "LANGSMITH_TRACING": "true" if enabled else "false",
            "LANGSMITH_API_KEY": api_key,
            "LANGSMITH_PROJECT": "contract-analysis-tests",
            "CONTRACT_ANALYSIS_TRACE_CONTENT": "true" if content else "false",
        }
    )


def make_tracer(client: Any | None = None, *, content: bool = False) -> AnalysisTracer:
    return create_tracer(obs_settings(content=content), client=client or FakeLangSmithClient())


@pytest.fixture
def fake_client() -> FakeLangSmithClient:
    return FakeLangSmithClient()


@pytest.fixture
def app_settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-observability-key",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
        }
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --------------------------------------------------------------- fake model
class FakeAIResponse:
    def __init__(self, content: str = "No tools needed.") -> None:
        self.content = content
        self.tool_calls: list[Any] = []
        self.usage_metadata = {"input_tokens": 11, "output_tokens": 7, "total_tokens": 18}
        self.response_metadata = {
            "token_usage": {"prompt_tokens": 11, "completion_tokens": 7},
            "model_name": "gpt-4.1-mini-2025-04-14",
            "finish_reason": "stop",
        }


class FakeChatModel:
    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0

    async def ainvoke(self, messages: Any, config: Any = None) -> FakeAIResponse:
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        return FakeAIResponse()

    def bind_tools(self, tools: Any) -> FakeChatModel:
        return self

    def with_structured_output(self, schema: Any) -> FakeChatModel:
        return self


# ------------------------------------------------------------ graph harness
def build_pdf(path: Path, text: str = CLAUSE) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    path.write_bytes(doc.tobytes())
    doc.close()
    return path


def two_task_plan(chunk_id: str) -> PlanDraft:
    classification = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation=f"Services agreement between {PARTY_A} and {PARTY_B}.",
        evidence=[],
    )
    assignment = RuleAssignment(
        rule_id="GEN-01",
        applicable=True,
        applicability_reason="Always applicable.",
        initial_chunk_ids=[chunk_id],
    )
    tag = ChunkTag(
        chunk_id=chunk_id,
        topics=["parties", "fees"],
        rule_ids=["GEN-01"],
        agent_roles=[SpecialistRole.COMPLETENESS, SpecialistRole.FINANCIAL],
        rationale="Tagged for observability test.",
    )
    tasks = [
        TaskDraft(
            agent_role=SpecialistRole.COMPLETENESS,
            rule_ids=["GEN-01"],
            initial_chunk_ids=[chunk_id],
            objective=f"Inspect parties {PARTY_A} and {PARTY_B}.",
        ),
        TaskDraft(
            agent_role=SpecialistRole.FINANCIAL,
            rule_ids=["GEN-01"],
            initial_chunk_ids=[chunk_id],
            objective=f"Inspect fee of {AMOUNT}.",
        ),
    ]
    return PlanDraft(
        classification=classification,
        rule_assignments=[assignment],
        chunk_tags=[tag],
        tasks=tasks,
    )


@dataclass
class GraphRun:
    result: dict[str, Any]
    runtime: Runtime
    adapter: RuntimeAdapter
    tracer: AnalysisTracer
    worker_windows: dict[str, tuple[float, float]] = field(default_factory=dict)


async def run_traced_graph(
    tmp_path: Path,
    settings: Settings,
    tracer: AnalysisTracer,
    *,
    thread_id: str = "obs_thread",
    ambiguous: bool = False,
    worker_delay: float = 0.15,
    analyze_hook: Callable[..., Any] | None = None,
) -> GraphRun:
    """Run the real compiled graph with mocked planning/specialists/verification/embeddings."""
    from contract_analysis.planning.planner import _materialize_plan

    pdf_path = build_pdf(tmp_path / "contract.pdf")
    runtime = Runtime.from_settings(
        settings,
        analysis_id=thread_id,
        document_id="pending",
        execution_budget=initial_execution_budget(),
        thread_id=thread_id,
        tracer=tracer,
    )
    runtime.llm._client = FakeChatModel()  # type: ignore[assignment]
    adapter = RuntimeAdapter(runtime)
    windows: dict[str, tuple[float, float]] = {}

    async def fake_create_plan(state, rt):
        return _materialize_plan(two_task_plan(state["clause_chunks"][0].chunk_id), state, iteration=0)

    async def fake_analyze(task, state, rt):
        loop = asyncio.get_running_loop()
        start = loop.time()
        await rt.invoke_llm(
            [{"role": "user", "content": CLAUSE}], task_id=task.task_id
        )
        await rt.keyword_search("fees invoice", 3, None, task.task_id)
        if analyze_hook is not None:
            await analyze_hook(task, state, rt)
        await asyncio.sleep(worker_delay)
        windows[task.task_id] = (start, loop.time())
        status = FindingStatus.AMBIGUOUS if ambiguous and task.agent_role == SpecialistRole.FINANCIAL else FindingStatus.CLEAR
        finding = make_finding(f"finding_{task.agent_role.value.lower()}", status=status, severity=Severity.NONE)
        update: dict[str, Any] = {"rule_id": "GEN-01", "task_id": task.task_id, "agent_role": task.agent_role}
        if status == FindingStatus.AMBIGUOUS:
            update["alternative_interpretations"] = [
                f"{PARTY_A} pays on receipt", f"{PARTY_B} invoices monthly"
            ]
        return [finding.model_copy(update=update)]

    async def fake_verify(state, rt):
        return [
            VerificationResult(
                finding_id=fid,
                verdict=Verdict.SUPPORTED,
                explanation="Supported.",
            )
            for fid in (state.get("findings") or {})
        ]

    # The gateway's span hooks are bypassed here; embedding spans are tested directly.
    async def fake_embed(texts, **kwargs):
        return [[0.1, 0.2, 0.3] for _ in texts]

    with (
        patch("contract_analysis.graph.builder.create_plan", side_effect=fake_create_plan),
        patch("contract_analysis.graph.builder.replan", side_effect=fake_create_plan),
        patch("contract_analysis.graph.builder.validate_plan", return_value=[]),
        patch("contract_analysis.graph.builder.analyze_task", side_effect=fake_analyze),
        patch("contract_analysis.graph.builder.verify_findings", side_effect=fake_verify),
        patch.object(runtime.embeddings, "embed_texts", side_effect=fake_embed),
    ):
        async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
            compiled = compile_analysis_graph(checkpointer=checkpointer)
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "runtime_adapter": adapter,
                    "pdf_path": str(pdf_path),
                    "interactive": False,
                },
                "recursion_limit": settings.execution_limits.langgraph_recursion_limit,
            }
            with tracer.analysis_root(
                metadata=root_metadata(
                    runtime, thread_id=thread_id, run_kind="analysis", interactive=False
                ),
                inputs={"filename": pdf_path.name},
            ):
                initial = {
                    "analysis_id": thread_id,
                    "execution_budget": initial_execution_budget(),
                    "observability_context": tracer.correlation_context(
                        analysis_id=thread_id, thread_id=thread_id
                    ),
                }
                result = await compiled.ainvoke(initial, config)
                status = final_status(result)
                tracer.finish(result, status=status, final=status != "interrupted_for_human_review")
    tracer.flush()
    return GraphRun(result=result, runtime=runtime, adapter=adapter, tracer=tracer, worker_windows=windows)


def llm_message(text: str = CLAUSE) -> list[HumanMessage]:
    return [HumanMessage(content=text)]
