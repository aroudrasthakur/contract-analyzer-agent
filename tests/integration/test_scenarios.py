"""End-to-end integration scenarios with mocked LLM/embeddings."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest

from contract_analysis.core.models import (
    AnalysisPlan,
    AnalysisTask,
    ChunkTag,
    Confidence,
    ContractClassification,
    ContractType,
    FindingStatus,
    RuleAssignment,
    Severity,
    SpecialistRole,
)
from contract_analysis.core.state import initial_execution_budget
from contract_analysis.graph.builder import compile_analysis_graph
from contract_analysis.planning.schemas import PlanDraft, TaskDraft
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.checkpoints import CheckpointSession
from contract_analysis.runtime.context import Runtime
from tests.core.conftest import DOC_ID, make_finding


def _build_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _minimal_plan_draft(chunk_id: str) -> PlanDraft:
    classification = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Integration fixture classification.",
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
        topics=["parties"],
        rule_ids=["GEN-01"],
        agent_roles=[SpecialistRole.COMPLETENESS],
        rationale="Tagged for integration test.",
    )
    task = TaskDraft(
        agent_role=SpecialistRole.COMPLETENESS,
        rule_ids=["GEN-01"],
        initial_chunk_ids=[chunk_id],
        objective="Inspect contracting parties.",
    )
    return PlanDraft(
        classification=classification,
        rule_assignments=[assignment],
        chunk_tags=[tag],
        tasks=[task],
    )


@pytest.mark.asyncio
async def test_scenario_successful_pipeline(tmp_path, monkeypatch):
    pdf_path = tmp_path / "contract.pdf"
    clause = (
        "1. Parties. Alpha Corp and Beta LLC enter this Services Agreement. "
        "Payment shall be due within thirty (30) days of invoice."
    )
    pdf_path.write_bytes(_build_pdf_bytes(clause))

    settings_env = {
        "OPENAI_API_KEY": "sk-test-key",
        "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
        "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
    }
    from contract_analysis.core.config import Settings

    settings = Settings.from_env(settings_env)
    settings.ensure_runtime_dirs()

    runtime = Runtime.from_settings(
        settings,
        analysis_id="integration_success",
        document_id="pending",
        execution_budget=initial_execution_budget(),
    )
    adapter = RuntimeAdapter(runtime)

    from contract_analysis.planning.planner import _materialize_plan

    async def fake_create_plan(state, rt):
        chunk_id = state["clause_chunks"][0].chunk_id
        draft = _minimal_plan_draft(chunk_id)
        return _materialize_plan(draft, state, iteration=0)

    async def fake_replan(state, rt):
        return await fake_create_plan(state, rt)

    async def fake_analyze(task, state, rt):
        return [
            make_finding(
                "finding_gen01",
                status=FindingStatus.CLEAR,
                severity=Severity.NONE,
            ).model_copy(update={"rule_id": "GEN-01", "task_id": task.task_id})
        ]

    async def fake_verify(state, rt):
        from contract_analysis.core.models import Verdict, VerificationResult

        return [
            VerificationResult(
                finding_id="finding_gen01",
                verdict=Verdict.SUPPORTED,
                explanation="Supported by party clause.",
            )
        ]

    embed_count = {"n": 0}

    async def fake_embed(texts, **kwargs):
        embed_count["n"] += 1
        return [[0.1, 0.2, 0.3] for _ in texts]

    with (
        patch("contract_analysis.graph.builder.create_plan", side_effect=fake_create_plan),
        patch("contract_analysis.graph.builder.replan", side_effect=fake_replan),
        patch("contract_analysis.graph.builder.validate_plan", return_value=[]),
        patch("contract_analysis.graph.builder.analyze_task", side_effect=fake_analyze),
        patch("contract_analysis.graph.builder.verify_findings", side_effect=fake_verify),
        patch.object(adapter.runtime.embeddings, "embed_texts", side_effect=fake_embed),
    ):
        async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
            compiled = compile_analysis_graph(checkpointer=checkpointer)
            config = {
                "configurable": {
                    "thread_id": "integration_success",
                    "runtime_adapter": adapter,
                    "pdf_path": str(pdf_path),
                    "interactive": False,
                },
                "recursion_limit": settings.execution_limits.langgraph_recursion_limit,
            }
            final = await compiled.ainvoke(
                {"analysis_id": "integration_success", "execution_budget": initial_execution_budget()},
                config,
            )

    assert final.get("final_report") is not None
    assert final["final_report"].document_id != "0" * 64


@pytest.mark.asyncio
async def test_fresh_run_clears_stale_errors_and_dispatches_specialists(
    tmp_path, monkeypatch
):
    """Re-invoking analyze must not merge prior checkpoint errors or terminated budget."""
    pdf_path = tmp_path / "contract.pdf"
    clause = (
        "1. Parties. Alpha Corp and Beta LLC enter this Services Agreement. "
        "Payment shall be due within thirty (30) days of invoice."
    )
    pdf_path.write_bytes(_build_pdf_bytes(clause))

    settings_env = {
        "OPENAI_API_KEY": "sk-test-key",
        "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
        "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
    }
    from contract_analysis.core.config import Settings

    settings = Settings.from_env(settings_env)
    settings.ensure_runtime_dirs()
    thread_id = "integration_stale_rerun"

    from contract_analysis.planning.planner import _materialize_plan

    async def fake_create_plan(state, rt):
        chunk_id = state["clause_chunks"][0].chunk_id
        draft = _minimal_plan_draft(chunk_id)
        return _materialize_plan(draft, state, iteration=0)

    async def fake_analyze(task, state, rt):
        return [
            make_finding(
                "finding_gen01_rerun",
                status=FindingStatus.CLEAR,
                severity=Severity.NONE,
            ).model_copy(update={"rule_id": "GEN-01", "task_id": task.task_id})
        ]

    async def fake_verify(state, rt):
        from contract_analysis.core.models import Verdict, VerificationResult

        return [
            VerificationResult(
                finding_id="finding_gen01_rerun",
                verdict=Verdict.SUPPORTED,
                explanation="Supported.",
            )
        ]

    async def fake_embed(texts, **kwargs):
        return [[0.1, 0.2, 0.3] for _ in texts]

    from contract_analysis.runtime.checkpoints import clear_analysis_thread

    runtime = Runtime.from_settings(
        settings,
        analysis_id=thread_id,
        document_id="pending",
        execution_budget=initial_execution_budget(),
    )
    adapter = RuntimeAdapter(runtime)

    with (
        patch("contract_analysis.graph.builder.create_plan", side_effect=fake_create_plan),
        patch("contract_analysis.graph.builder.replan", side_effect=fake_create_plan),
        patch("contract_analysis.graph.builder.validate_plan", return_value=[]),
        patch("contract_analysis.graph.builder.analyze_task", side_effect=fake_analyze),
        patch("contract_analysis.graph.builder.verify_findings", side_effect=fake_verify),
        patch.object(adapter.runtime.embeddings, "embed_texts", side_effect=fake_embed),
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
            initial = {
                "analysis_id": thread_id,
                "execution_budget": initial_execution_budget(),
                "errors": ["planning failed: TimeoutError"],
                "iteration": 3,
            }
            await compiled.ainvoke(initial, config)
            await clear_analysis_thread(checkpointer, thread_id, settings)
            runtime2 = Runtime.from_settings(
                settings,
                analysis_id=thread_id,
                document_id="pending",
                execution_budget=initial_execution_budget(),
            )
            adapter2 = RuntimeAdapter(runtime2)
            config["configurable"]["runtime_adapter"] = adapter2
            final = await compiled.ainvoke(
                {
                    "analysis_id": thread_id,
                    "execution_budget": initial_execution_budget(),
                },
                config,
            )

    assert "planning failed: TimeoutError" not in (final.get("errors") or [])
    assert final.get("findings")
    assert final["final_report"] is not None


@pytest.mark.asyncio
async def test_scenario_fabricated_citation_rejected(tmp_path):
    from contract_analysis.core.models import Document, Evidence, ExtractionStatus, Page
    from contract_analysis.validation import validate_citations

    doc = Document(
        document_id=DOC_ID,
        filename="fabrication.pdf",
        page_count=1,
        pages=[
            Page(page_number=1, text="Only real clause text.", extraction_status=ExtractionStatus.COMPLETE),
        ],
    )
    finding = make_finding(
        "f_bad",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    )
    bad_evidence = Evidence(
        document_id=DOC_ID,
        chunk_id="chunk_x",
        section_id="sec_x",
        page_number=1,
        exact_quote="Fabricated quote",
        start_offset=0,
        end_offset=16,
    )
    finding = finding.model_copy(update={"evidence": [bad_evidence]})
    from contract_analysis.core.models import FindingRecord

    state = {
        "document": doc,
        "clause_chunks": [],
        "findings": {"f_bad": FindingRecord(finding_id="f_bad", current_revision=1, current=finding)},
    }
    issues = validate_citations(state)  # type: ignore[arg-type]
    assert any(i.issue_type.value == "INVALID_CITATION" for i in issues)