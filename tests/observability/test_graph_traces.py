"""Architecture-v2 graph traces with mocked model calls and in-memory LangSmith."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_analysis.core.config import Settings
from contract_analysis.core.models import ToolCall
from contract_analysis.graph.execution import resume_review, start_review
from contract_analysis.observability.instrument import (
    SPAN_CITATION_VALIDATION,
    SPAN_DOCUMENT_INGESTION,
    SPAN_PAGE_LOOKUP,
    SPAN_REVIEW_AGENT,
    SPAN_RULE_COVERAGE,
    SPAN_TOOL_EXECUTION,
)
from tests.integration.review_helpers import (
    LIABILITY_QUOTE,
    FakeReviewModel,
    assistant_json,
    assistant_tools,
    complete_review_payload,
    write_contract_pdf,
)
from tests.observability.conftest import (
    FakeLangSmithClient,
    make_tracer,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-observability-key",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        }
    )


@pytest.mark.asyncio
async def test_v2_trace_hierarchy_tools_validation_and_content_protection(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    model = FakeReviewModel(
        [
            assistant_tools(
                ToolCall(
                    tool_call_id="call_page",
                    name="lookup_page",
                    arguments={"page_number": 1},
                )
            ),
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="trace_v2",
        interactive=False,
        review_model=model,
        tracer=tracer,
    )
    assert result.get("final_report") is not None
    names = {run["name"] for run in client.runs.values()}
    assert "Contract Analysis" in names
    assert SPAN_DOCUMENT_INGESTION in names
    assert SPAN_REVIEW_AGENT in names
    assert SPAN_TOOL_EXECUTION in names or SPAN_PAGE_LOOKUP in names
    assert SPAN_CITATION_VALIDATION in names or "Validate Review" in names
    assert SPAN_RULE_COVERAGE in names or "Validate Review" in names
    assert "Financial Agent" not in names
    assert "Verification Agent" not in names
    assert "Planning Agent" not in names
    serialized = client.serialized()
    assert "Northbridge Analytics LLC" not in serialized
    assert "monthly fee of $1,000.00" not in serialized
    metrics = result["execution_metrics"]
    assert metrics.review_iterations >= 1
    assert metrics.tool_calls >= 1
    assert metrics.recursion_limit == 50
    from contract_analysis.observability.metrics import compute_review_metrics

    review_metrics = compute_review_metrics(result)
    assert review_metrics["citation_validity_rate"]["denominator"] >= 1
    assert review_metrics["rule_coverage_rate"]["denominator"] >= 1
    assert review_metrics["validation_passes"] >= 1 or result["execution_metrics"].validation_passes >= 1


@pytest.mark.asyncio
async def test_v2_resume_trace_correlation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    client = FakeLangSmithClient()
    tracer = make_tracer(client)
    payload = complete_review_payload(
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
    paused = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="trace_resume",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
        tracer=tracer,
    )
    previous = dict(paused.get("observability_context") or {})
    client2 = FakeLangSmithClient()
    tracer2 = make_tracer(client2)
    items = list((paused.get("human_review_items") or {}).values())
    assert items
    await resume_review(
        "trace_resume",
        [
            {
                "review_id": items[0].review_id,
                "decision_type": "LEAVE_UNRESOLVED",
                "justification": "Leave open.",
                "reviewer": "reviewer-trace",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        interactive=False,
        review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
        tracer=tracer2,
    )
    names = {run["name"] for run in client2.runs.values()}
    assert "Contract Analysis Continuation" in names or "Contract Analysis" in names
    if previous.get("root_trace_id") and client2.by_name("Contract Analysis Continuation"):
        continuation = client2.one("Contract Analysis Continuation")
        assert continuation["metadata"].get("continuation_of_trace_id") == previous.get("root_trace_id")
    serialized = client2.serialized()
    assert "reviewer-trace" not in serialized
    assert LIABILITY_QUOTE not in serialized
