"""Mocked presentation-only executive summary tests."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from contract_analysis.core.models import AnalysisRunStatus, OverallStatus
from contract_analysis.graph.nodes import generate_report_node
from contract_analysis.reporting.llm_summary import (
    SUMMARY_SYSTEM_PROMPT,
    build_summary_payload,
    rewrite_executive_summary,
    summary_payload_json,
)
from contract_analysis.reporting.report import build_report
from tests.reporting.test_review_reporting import _complete_review_state


class FakeSummaryModel:
    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[dict[str, str]] = []

    async def complete(self, *, system_prompt: str, user_payload: str) -> str:
        self.calls.append({"system_prompt": system_prompt, "user_payload": user_payload})
        if self.error is not None:
            raise self.error
        return self.text


def _config(summary_model: FakeSummaryModel | None) -> dict:
    runtime = SimpleNamespace(summary_model=summary_model)
    adapter = SimpleNamespace(runtime=runtime)
    return {"configurable": {"runtime_adapter": adapter}}


def _report_without_summary(report):
    return report.model_dump(mode="json", exclude={"executive_summary"})


def test_summary_payload_omits_contract_text_and_conversation() -> None:
    state = _complete_review_state()
    report = build_report(state)
    payload = build_summary_payload(report, state)
    serialized = summary_payload_json(report, state)
    document = state["document"]
    assert "messages" not in payload
    assert "review_rules" not in payload
    assert document.pages[0].text not in serialized
    assert payload["document"]["filename"] == document.filename
    assert payload["findings"]
    assert payload["findings"][0]["evidence"][0]["exact_quote"]
    assert "Do not introduce findings" in SUMMARY_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_successful_rewrite_replaces_only_executive_summary() -> None:
    state = _complete_review_state()
    original = build_report(state)
    model = FakeSummaryModel("Readable summary of the existing findings.")
    rewritten = await rewrite_executive_summary(original, state, model)
    assert rewritten.executive_summary == "Readable summary of the existing findings."
    assert _report_without_summary(rewritten) == _report_without_summary(original)
    assert rewritten.human_decisions == original.human_decisions
    assert rewritten.verified_findings == original.verified_findings
    assert model.calls
    payload = json.loads(model.calls[0]["user_payload"])
    assert "findings" in payload
    assert state["document"].pages[0].text not in model.calls[0]["user_payload"]


@pytest.mark.asyncio
async def test_provider_failure_and_empty_output_keep_deterministic_summary() -> None:
    state = _complete_review_state()
    original = build_report(state)
    failed = await rewrite_executive_summary(
        original, state, FakeSummaryModel(error=RuntimeError("provider unavailable"))
    )
    empty = await rewrite_executive_summary(original, state, FakeSummaryModel("   "))
    assert failed.executive_summary == original.executive_summary
    assert empty.executive_summary == original.executive_summary
    assert _report_without_summary(failed) == _report_without_summary(original)


@pytest.mark.asyncio
async def test_generate_report_node_rewrites_completed_summary() -> None:
    state = _complete_review_state()
    original = build_report(state)
    assert original.overall_analysis_status in {
        OverallStatus.COMPLETE,
        OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES,
    }
    model = FakeSummaryModel("Presentation summary.")
    result = await generate_report_node(state, _config(model))
    report = result["final_report"]
    assert report.executive_summary == "Presentation summary."
    assert _report_without_summary(report) == _report_without_summary(original)
    assert report.human_decisions == original.human_decisions
    assert [item.finding_id for item in report.verified_findings] == [
        item.finding_id for item in original.verified_findings
    ]
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_failed_and_incomplete_reports_skip_summary_call() -> None:
    failed_state = _complete_review_state()
    failed_state["run_status"] = AnalysisRunStatus.FAILED
    failed_state["errors"] = ["PDF parse failed"]
    failed_model = FakeSummaryModel("should not be used")
    failed = await generate_report_node(failed_state, _config(failed_model))
    assert failed_model.calls == []
    assert failed["final_report"].overall_analysis_status == OverallStatus.FAILED

    incomplete_state = _complete_review_state()
    incomplete_state["run_status"] = AnalysisRunStatus.INCOMPLETE
    incomplete_state["errors"] = ["GraphRecursionError: recursion limit reached"]
    incomplete_model = FakeSummaryModel("should not be used")
    incomplete = await generate_report_node(incomplete_state, _config(incomplete_model))
    assert incomplete_model.calls == []
    assert incomplete["final_report"].overall_analysis_status == OverallStatus.PARTIAL
    deterministic = build_report(incomplete_state)
    assert incomplete["final_report"].executive_summary == deterministic.executive_summary


@pytest.mark.asyncio
async def test_missing_document_skips_summary_call() -> None:
    state = _complete_review_state()
    state["document"] = None
    state["run_status"] = AnalysisRunStatus.FAILED
    state["errors"] = ["Document missing"]
    model = FakeSummaryModel("should not be used")
    result = await generate_report_node(state, _config(model))
    assert model.calls == []
    assert result["final_report"].overall_analysis_status == OverallStatus.FAILED

