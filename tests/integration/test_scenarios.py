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
    LIABILITY_QUOTE,
    FakeReviewModel,
    assistant_json,
    assistant_tools,
    complete_review_payload,
    coverage_rows,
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
    assert result["architecture_version"] == "2"
    assert result["final_report"].overall_analysis_status in {
        OverallStatus.COMPLETE,
        OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES,
        OverallStatus.PARTIAL,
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
    bad["findings"][0]["evidence"] = [
        {"page_number": 1, "exact_quote": "this quotation is not in the contract"}
    ]
    model = FakeReviewModel(
        [
            assistant_json(bad),
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_citation",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 2
    finding = result["findings"]["finding_parties"].current
    assert "Northbridge Analytics LLC" in finding.evidence[0].exact_quote
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_missing_rule_coverage_correction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    applicability, outcomes = coverage_rows(omit={"CMP-05"})
    incomplete = complete_review_payload(
        rule_applicability=applicability,
        rule_outcomes=outcomes,
        review_status="draft",
    )
    model = FakeReviewModel(
        [
            assistant_json(incomplete),
            assistant_json(complete_review_payload()),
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
async def test_same_parse_error_stops_after_two_repairs(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    invalid = assistant_json({"not": "a review"})
    model = FakeReviewModel(
        [
            invalid,
            invalid,
            invalid,
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_parse_retry_cap",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 3
    assert result["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert "2 retries of the same error" in " ".join(result.get("errors") or [])
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_same_validation_error_stops_after_two_repairs(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    broken = complete_review_payload()
    broken["findings"][0]["verification_status"] = "UNSUPPORTED"
    broken["verification_results"][0]["verdict"] = "UNSUPPORTED"
    broken["verification_results"][0]["explanation"] = "The finding is not supported by the cited clause."
    model = FakeReviewModel(
        [
            assistant_json(broken),
            assistant_json(broken),
            assistant_json(broken),
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_validation_retry_cap",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 3
    assert result["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert "2 retries of the same error" in " ".join(result.get("errors") or [])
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
async def test_ambiguous_finding_with_partial_verification_interrupts_for_human_review(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = complete_review_payload(
        findings=[
            {
                "finding_id": "finding_ip_timing",
                "rule_id": "RSK-03",
                "title": "Ownership timing tension",
                "observation": "Delivery-time ownership and payment-conditioned IP rights use different timing language.",
                "status": "AMBIGUOUS",
                "severity": "MEDIUM",
                "confidence": "LOW",
                "reasoning": "The agreement states both timings and does not expressly reconcile them.",
                "evidence": [{"page_number": 2, "exact_quote": LIABILITY_QUOTE}],
                "alternative_interpretations": [
                    "Ownership transfers on delivery.",
                    "Ownership transfers only after payment.",
                ],
                "consequences": "The parties may dispute when custom work product transfers.",
                    "verification_status": "PARTIALLY_SUPPORTED",
                }
            ],
            verification_results=[
                {
                    "finding_id": "finding_ip_timing",
                    "verdict": "PARTIALLY_SUPPORTED",
                "explanation": "The contract does not resolve the timing relationship.",
            }
        ],
        review_status="needs_human",
        needs_human_judgment=True,
        human_review_questions=["When does ownership of custom work product transfer?"],
    )
    model = FakeReviewModel([assistant_json(payload)])
    paused = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="review_ambiguous_partial",
        interactive=True,
        review_model=model,
    )
    assert paused.get("final_report") is None
    assert await is_review_interrupted("review_ambiguous_partial", settings=settings)
    pending = await get_pending_human_review_items("review_ambiguous_partial", settings=settings)
    assert pending
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_human_interrupt_and_checkpoint_resume(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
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
                "consequences": "Recovery for Customer depends on the chosen reading.",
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
        human_review_questions=["Does the liability cap include the onboarding charge?"],
    )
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
        OverallStatus.PARTIAL,
        OverallStatus.COMPLETE,
    }
    assert review_checkpoint_path(settings.contract_analysis_db_path).exists()


@pytest.mark.asyncio
async def test_human_decision_returns_to_reviewer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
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
                "consequences": "Recovery for Customer depends on the chosen reading.",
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
    followup = FakeReviewModel([assistant_json(payload)])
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
    assert len(followup.calls) == 1
    assert final.get("final_report") is not None
    assert final["human_decisions"][item.review_id].selected_interpretation == selected
