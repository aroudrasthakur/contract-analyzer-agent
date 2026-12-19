"""Regression tests for invalid completeness, unsafe repairs and cache keys."""
from copy import deepcopy

import pytest

from contract_analysis.core.models import AnalysisRunStatus, OverallStatus, Severity
from contract_analysis.graph.execution import get_pending_human_review_items, resume_review, start_review
from contract_analysis.runtime.analysis_cache import ValidatedAnalysisCache, cache_eligible
from tests.integration.test_orchestration import _settings
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    complete_review_payload,
    human_ambiguity_payload,
    targeted_repair_payload,
    write_contract_pdf,
)


def _row(payload):
    return payload["rulebook_assessments"][0]["criterion_assessments"][0]


async def _run(tmp_path, payload, *repairs, interactive=False, name="regression"):
    pdf = tmp_path / "contract.pdf"
    write_contract_pdf(pdf)
    model = FakeReviewModel([assistant_json(item) for item in (payload, *repairs)])
    result = await start_review(
        pdf_path=pdf, settings=_settings(tmp_path), analysis_id=name,
        interactive=interactive, review_model=model,
    )
    return result, model


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["UNVERIFIED", "RISK_IDENTIFIED"])
async def test_unresolved_criterion_cannot_complete_or_cache(tmp_path, outcome):
    payload = complete_review_payload()
    row = _row(payload)
    row.update(proposed_outcome=outcome)
    if outcome == "UNVERIFIED":
        row["verification_failure_reason"] = "The available text does not establish this."
    else:
        row.update(risk_explanation="Contractual exposure remains.",
                   severity="HIGH", severity_justification="Material exposure.",
                   materiality="MATERIAL", materiality_justification="Financial impact.",
                   practical_consequences="Potential loss.")
    empty = targeted_repair_payload()
    result, model = await _run(tmp_path, payload, empty, empty)
    assert len(model.calls) >= 2
    assert result["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert result["final_report"].overall_analysis_status == OverallStatus.INCOMPLETE
    assert not cache_eligible(result)
    assert ValidatedAnalysisCache(_settings(tmp_path)).lookup(result["analysis_fingerprint"]) is None


@pytest.mark.asyncio
async def test_material_unknown_applicability_interrupts_without_finding(tmp_path):
    payload = complete_review_payload()
    row = _row(payload)
    row.update(applicability="UNKNOWN", proposed_outcome="UNVERIFIED",
               verification_failure_reason="Business context is unavailable.",
               materiality="MATERIAL", materiality_justification="Changes obligations.")
    cid = row["criterion_id"]
    result, model = await _run(tmp_path, payload, interactive=True)
    assert len(model.calls) == 1
    assert result["run_status"] == AnalysisRunStatus.AWAITING_HUMAN
    pending = await get_pending_human_review_items("regression", settings=_settings(tmp_path))
    item = next(item for item in pending if cid in item.related_criterion_ids)
    assert item.explanation and item.recommended_action
    resumed = FakeReviewModel([])
    final = await resume_review("regression", [{
        "review_id": item.review_id, "decision_type": "LEAVE_UNRESOLVED",
        "justification": "Business context is not available.", "reviewer": "test",
        "timestamp": "2026-12-18T00:00:00+00:00",
    }], settings=_settings(tmp_path), interactive=False, review_model=resumed)
    assert not resumed.calls
    assert final["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert not await get_pending_human_review_items("regression", settings=_settings(tmp_path))


@pytest.mark.asyncio
async def test_targeted_repair_does_not_rewrite_unrelated_assessment(tmp_path):
    baseline = complete_review_payload()
    groups = baseline["rulebook_assessments"]
    unrelated = deepcopy(groups[0]["criterion_assessments"][0])
    missing = deepcopy(groups[-1]["criterion_assessments"][0])
    payload = complete_review_payload(omit_criteria=[missing["criterion_id"]])
    unrelated["reasoning"] = "UNAUTHORIZED REWRITE"
    repair = targeted_repair_payload(
        missing_criterion_assessments=[missing],
        corrected_criterion_assessments=[unrelated],
        evidence=baseline["evidence"],
    )
    result, _ = await _run(tmp_path, payload, repair, targeted_repair_payload())
    assert result["criterion_assessments"][unrelated["criterion_id"]].reasoning != "UNAUTHORIZED REWRITE"
    assert result["criterion_assessments"][missing["criterion_id"]].reasoning == missing["reasoning"]


@pytest.mark.asyncio
async def test_high_material_ambiguity_retains_severity(tmp_path):
    result, _ = await _run(tmp_path, human_ambiguity_payload(), interactive=True)
    assert result["run_status"] == AnalysisRunStatus.AWAITING_HUMAN
    finding = next(record.current for record in result["findings"].values()
                   if record.current.local_finding_reference == "F-LIAB")
    assert finding.severity == Severity.HIGH


@pytest.mark.asyncio
@pytest.mark.parametrize("open_status", ["NOT_EXAMINED", "INSUFFICIENT_INFORMATION"])
async def test_open_ended_review_must_be_explicitly_completed(tmp_path, open_status):
    payload = complete_review_payload(open_ended_review_status=open_status)
    empty = targeted_repair_payload()
    result, _ = await _run(tmp_path, payload, empty, empty)
    assert result["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert not cache_eligible(result)


@pytest.mark.asyncio
async def test_open_ended_review_can_be_completed_by_targeted_repair(tmp_path):
    payload = complete_review_payload(open_ended_review_status="NOT_EXAMINED")
    repair = targeted_repair_payload(open_ended_review_status="ASSESSED",
                                     open_ended_review_summary="Independent review completed.")
    result, model = await _run(tmp_path, payload, repair)
    assert len(model.calls) == 2
    assert result["run_status"] == AnalysisRunStatus.COMPLETE


@pytest.mark.asyncio
async def test_actual_prompt_change_invalidates_cache(tmp_path, monkeypatch):
    from contract_analysis.agents import prompts, review_context
    first, _ = await _run(tmp_path, complete_review_payload(), name="first")
    new_prompt = prompts.REVIEWER_SYSTEM_PROMPT + "\nA new review instruction."
    monkeypatch.setattr(prompts, "REVIEWER_SYSTEM_PROMPT", new_prompt)
    monkeypatch.setattr(review_context, "REVIEWER_SYSTEM_PROMPT", new_prompt)
    second, model = await _run(tmp_path, complete_review_payload(), name="second")
    assert len(model.calls) == 1
    assert first["analysis_fingerprint"] != second["analysis_fingerprint"]
