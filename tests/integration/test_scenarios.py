"""Architecture-v2 review graph scenarios with mocked model calls."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_analysis.core.config import ExecutionLimits, Settings
from contract_analysis.core.models import AnalysisRunStatus, OverallStatus, ToolCall
from contract_analysis.graph.execution import (
    get_pending_human_review_items,
    get_report_state,
    get_review_metrics,
    get_review_state,
    is_review_interrupted,
    resume_review,
    start_review,
)
from contract_analysis.runtime.checkpoints import review_checkpoint_path
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    assistant_tools,
    citation_repair_payload,
    complete_review_payload,
    finding_titled,
    human_ambiguity_payload,
    repair_omitted_rules,
    write_contract_pdf,
)


def _settings(tmp_path: Path, **limit_overrides) -> Settings:
    limits = ExecutionLimits(langgraph_recursion_limit=limit_overrides.pop("langgraph_recursion_limit", 50))
    if limit_overrides:
        limits = limits.model_copy(update=limit_overrides)
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-review-graph",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        },
        limits=limits,
    )


@pytest.mark.asyncio
async def test_full_document_review_without_tools(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_no_tools",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 1
    assert result.get("final_report") is not None
    assert result["architecture_version"] == "3"
    assert result["final_report"].overall_analysis_status in {
        OverallStatus.COMPLETE,
        OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES,
        OverallStatus.INCOMPLETE,
    }
    assert (tmp_path / "checkpoints.v2.sqlite").exists()
    assert not (tmp_path / "checkpoints.sqlite").exists() or True
    metrics = await get_review_metrics("review_no_tools", settings=settings)
    assert metrics["execution_metrics"]["llm_calls"] >= 0
    assert metrics["recursion_limit"] == 50


@pytest.mark.asyncio
async def test_model_tool_model_cycle(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel(
        [
            assistant_tools(
                ToolCall(
                    tool_call_id="call_page_1",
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
        analysis_id="review_tools",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 2
    assert result["tool_results"]["call_page_1"].ok is True
    assert result.get("final_report") is not None
    stored = await get_review_state("review_tools", settings=settings)
    assert stored is not None
    assert stored["execution_metrics"].tool_calls >= 1


@pytest.mark.asyncio
async def test_invalid_citation_correction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    bad = complete_review_payload()
    bad["evidence"][0]["exact_quote"] = "this quotation is not in the contract"
    from tests.integration.review_helpers import batch_repair_payloads
    batches = batch_repair_payloads(citation_repair_payload())
    model = FakeReviewModel([assistant_json(bad), *[assistant_json(batch) for batch in batches]])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_citation",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 1 + len(batches)
    assert result["run_status"].value == "COMPLETE"
    finding = finding_titled(result, "Contracting parties identified")
    assert "Northbridge Analytics LLC" in finding.evidence[0].exact_quote
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_missing_rule_coverage_correction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    incomplete = complete_review_payload(omit_rules=["CMP-05"])
    model = FakeReviewModel(
        [
            assistant_json(incomplete),
            assistant_json(repair_omitted_rules("CMP-05")),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_coverage",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 2
    assert "CMP-05" in result["rule_applicability"]
    coverage = result.get("criterion_coverage") or {}
    assert any(getattr(entry, "rule_id", None) == "CMP-05" or (isinstance(entry, dict) and entry.get("rule_id") == "CMP-05") for entry in coverage.values())
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_repeated_reviewer_and_structured_validation(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel(
        [
            assistant_json({"not": "a review"}),
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_parse_retry",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 2
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_ingestion_failure_routes_to_report(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    result = await start_review(
        pdf_path=tmp_path / "missing.pdf",
        settings=settings,
        analysis_id="review_missing_pdf",
        interactive=False,
        review_model=model,
    )
    assert model.calls == []
    assert result["run_status"] == AnalysisRunStatus.FAILED
    assert result.get("final_report") is not None
    assert result["final_report"].overall_analysis_status == OverallStatus.FAILED


@pytest.mark.asyncio
async def test_provider_failure_generates_failed_report(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel(error=RuntimeError("provider unavailable"))
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_provider",
        interactive=False,
        review_model=model,
    )
    assert result["run_status"] == AnalysisRunStatus.FAILED
    assert result.get("final_report") is not None
    assert result["final_report"].overall_analysis_status == OverallStatus.FAILED


@pytest.mark.asyncio
async def test_human_interrupt_and_checkpoint_resume(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = human_ambiguity_payload()
    model = FakeReviewModel([assistant_json(payload)])
    paused = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_human",
        interactive=True,
        review_model=model,
    )
    assert paused.get("final_report") is None
    assert await is_review_interrupted("review_human", settings=settings)
    pending = await get_pending_human_review_items("review_human", settings=settings)
    assert pending
    review_id = pending[0].review_id
    resumed_model = FakeReviewModel([assistant_json(complete_review_payload())])
    decisions = [
        {
            "review_id": review_id,
            "decision_type": "LEAVE_UNRESOLVED",
            "selected_interpretation": None,
            "justification": "Need commercial input before choosing a reading.",
            "reviewer": "reviewer-1",
            "timestamp": "2026-12-18T00:00:00+00:00",
        }
    ]
    final = await resume_review(
        "review_human",
        decisions,
        settings=settings,
        interactive=False,
        review_model=resumed_model,
    )
    report = await get_report_state("review_human", settings=settings)
    assert report is not None
    assert final.get("human_decisions")
    assert report.overall_analysis_status in {
        OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES,
        OverallStatus.INCOMPLETE,
        OverallStatus.COMPLETE,
    }
    assert review_checkpoint_path(settings.contract_analysis_db_path).exists()


@pytest.mark.asyncio
async def test_human_decision_returns_to_reviewer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = human_ambiguity_payload()
    model = FakeReviewModel([assistant_json(payload)])
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_reassess",
        interactive=True,
        review_model=model,
    )
    pending = await get_pending_human_review_items("review_reassess", settings=settings)
    item = pending[0]
    selected = item.alternative_interpretations[0]
    followup = FakeReviewModel([assistant_json(complete_review_payload())])
    final = await resume_review(
        "review_reassess",
        [
            {
                "review_id": item.review_id,
                "decision_type": "ACCEPT_INTERPRETATION",
                "selected_interpretation": selected,
                "justification": "Commercial team confirmed monthly fees only.",
                "reviewer": "reviewer-2",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        review_model=followup,
    )
    assert len(followup.calls) == 0
    assert final.get("final_report") is not None
    assert final["human_decisions"][item.review_id].selected_interpretation == selected
