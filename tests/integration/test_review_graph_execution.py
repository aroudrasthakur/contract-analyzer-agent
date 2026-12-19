"""Additional architecture-v2 graph execution tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from contract_analysis.core.config import ExecutionLimits, Settings
from contract_analysis.core.models import AnalysisRunStatus, OverallStatus, ToolCall
from contract_analysis.graph.review import REVIEW_GRAPH_NODES, compile_review_graph
from contract_analysis.graph.execution import get_review_metrics, resume_review, start_review
from contract_analysis.runtime.checkpoints import review_checkpoint_path
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    assistant_tools,
    complete_review_payload,
    write_contract_pdf,
)


def _settings(tmp_path: Path, *, recursion_limit: int = 50) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-review-graph",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        },
        limits=ExecutionLimits(langgraph_recursion_limit=recursion_limit),
    )


def test_review_graph_has_exactly_nine_nodes() -> None:
    compiled = compile_review_graph()
    nodes = set(compiled.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == set(REVIEW_GRAPH_NODES)


@pytest.mark.asyncio
async def test_recursion_limit_preserves_incomplete_checkpoint(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path, recursion_limit=3)
    looping = [
        assistant_tools(
            ToolCall(
                tool_call_id=f"call_{index}",
                name="lookup_page",
                arguments={"page_number": 1},
            )
        )
        for index in range(8)
    ]
    model = FakeReviewModel(looping)
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_recursion",
        interactive=False,
        review_model=model,
    )
    assert result["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert result.get("final_report") is not None
    assert result["final_report"].overall_analysis_status != OverallStatus.COMPLETE
    assert any("recursion" in error.lower() for error in result.get("errors") or [])
    metrics = await get_review_metrics("review_recursion", settings=settings)
    assert metrics["recursion_limit"] == 3


@pytest.mark.asyncio
async def test_resume_after_sqlite_reopen(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = complete_review_payload(
        findings=[
            {
                "finding_id": "finding_liability",
                "rule_id": "RSK-01",
                "title": "Liability cap interpretation",
                "observation": "The cap language supports competing readings.",
                "status": "AMBIGUOUS",
                "severity": "HIGH",
                "confidence": "LOW",
                "reasoning": "Fees paid is undefined.",
                "evidence": [
                    {
                        "page_number": 2,
                        "exact_quote": "Provider's aggregate liability shall not exceed fees paid in the prior three (3) months.",
                    }
                ],
                "alternative_interpretations": [
                    "The cap includes only monthly fees.",
                    "The cap includes monthly fees and the onboarding charge.",
                ],
                "consequences": "Damages exposure depends on the reading.",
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
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_reopen",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    db_path = review_checkpoint_path(settings.contract_analysis_db_path)
    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    assert tables
    from contract_analysis.graph.execution import get_pending_human_review_items

    pending = await get_pending_human_review_items("review_reopen", settings=settings)
    final = await resume_review(
        "review_reopen",
        [
            {
                "review_id": pending[0].review_id,
                "decision_type": "LEAVE_UNRESOLVED",
                "justification": "Leave open after process restart.",
                "reviewer": "reviewer-3",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
    )
    assert final.get("final_report") is not None
    metrics = await get_review_metrics("review_reopen", settings=settings)
    assert metrics["execution_metrics"]


@pytest.mark.asyncio
async def test_metrics_preserved_across_tool_cycle(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel(
        [
            assistant_tools(
                ToolCall(
                    tool_call_id="call_find",
                    name="find_exact_text",
                    arguments={"query": "monthly fee"},
                )
            ),
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_metrics",
        interactive=False,
        review_model=model,
    )
    metrics = result["execution_metrics"]
    assert metrics.review_iterations >= 1
    stored = await get_review_metrics("review_metrics", settings=settings)
    assert stored["execution_metrics"]["review_iterations"] >= 1
    assert stored["checkpoint_namespace"] == "architecture_v2"
