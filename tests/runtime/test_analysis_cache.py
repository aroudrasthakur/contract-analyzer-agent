"""Validated-analysis cache tests. No live model calls."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from contract_analysis.core.config import Settings
from contract_analysis.core.models import OverallStatus
from contract_analysis.graph.execution import get_pending_human_review_items, start_review
from contract_analysis.runtime.analysis_cache import ValidatedAnalysisCache, cache_path_for
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    complete_review_payload,
    human_ambiguity_payload,
    write_contract_pdf,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-cache-key",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        }
    )


@pytest.mark.asyncio
async def test_second_identical_analysis_replays_without_model_call(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    first_model = FakeReviewModel([assistant_json(complete_review_payload())])
    first = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_first",
        interactive=False,
        review_model=first_model,
    )
    assert len(first_model.calls) == 1
    assert first["final_report"].overall_analysis_status == OverallStatus.COMPLETE
    assert cache_path_for(settings).exists()

    second_model = FakeReviewModel([])
    second = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_second",
        interactive=False,
        review_model=second_model,
    )
    assert second_model.calls == []
    assert second.get("cache_status") == "replay"
    assert second["final_report"].analysis_fingerprint == first["final_report"].analysis_fingerprint
    assert second["final_report"].overall_analysis_status == OverallStatus.COMPLETE


@pytest.mark.asyncio
async def test_force_fresh_bypasses_cache_and_does_not_overwrite(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    first = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_canonical",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
    )
    fingerprint = first["analysis_fingerprint"]
    cache = ValidatedAnalysisCache(settings)
    canonical = cache.lookup(fingerprint)
    assert canonical is not None

    fresh_model = FakeReviewModel([assistant_json(complete_review_payload())])
    fresh = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_force_fresh",
        interactive=False,
        review_model=fresh_model,
        force_fresh=True,
    )
    assert len(fresh_model.calls) == 1
    assert fresh.get("cache_status") == "fresh"
    assert cache.lookup(fingerprint) == canonical


@pytest.mark.asyncio
async def test_replay_does_not_reuse_human_decisions(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_human_first",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(human_ambiguity_payload())]),
    )
    pending = await get_pending_human_review_items("cache_human_first", settings=settings)
    assert pending

    replay_model = FakeReviewModel([])
    replayed = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_human_second",
        interactive=True,
        review_model=replay_model,
    )
    assert replay_model.calls == []
    assert replayed.get("cache_status") == "replay"
    assert not (replayed.get("human_decisions") or {})
    pending_again = await get_pending_human_review_items("cache_human_second", settings=settings)
    assert pending_again


@pytest.mark.asyncio
async def test_invalid_cache_entry_is_treated_as_miss(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    first = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_valid",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
    )
    fingerprint = first["analysis_fingerprint"]
    cache = ValidatedAnalysisCache(settings)
    cache.invalidate(fingerprint)
    cache.commit_or_get(
        fingerprint,
        {
            "classification": None,
            "rule_applicability": {},
            "rule_outcomes": {},
            "criterion_assessments": {},
            "criterion_coverage": {},
            "extracted_facts": [],
            "verified_evidence": {},
            "findings": {},
            "verification_results": {},
            "validation_issues": {},
            "investigation_requests": [],
            "open_ended_review_status": "ASSESSED",
        },
    )
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="cache_revalidate",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 1
    assert result["final_report"].overall_analysis_status == OverallStatus.COMPLETE


@pytest.mark.asyncio
async def test_concurrent_uncached_workers_share_one_committed_result(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = complete_review_payload()

    async def _run(analysis_id: str) -> dict:
        return await start_review(
            pdf_path=pdf_path,
            settings=settings,
            analysis_id=analysis_id,
            interactive=False,
            review_model=FakeReviewModel([assistant_json(payload)]),
        )

    first, second = await asyncio.gather(_run("cache_conc_a"), _run("cache_conc_b"))
    assert first["analysis_fingerprint"] == second["analysis_fingerprint"]
    titles_a = sorted(record.current.title for record in first["findings"].values())
    titles_b = sorted(record.current.title for record in second["findings"].values())
    assert titles_a == titles_b
    cache = ValidatedAnalysisCache(settings)
    stored = cache.lookup(first["analysis_fingerprint"])
    assert stored is not None
    assert first["final_report"].overall_analysis_status == OverallStatus.COMPLETE
    assert second["final_report"].overall_analysis_status == OverallStatus.COMPLETE


def test_commit_or_get_is_atomic(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    cache = ValidatedAnalysisCache(settings)
    first, wrote_first = cache.commit_or_get("fp-1", {"open_ended_review_status": "ASSESSED", "marker": "a"})
    second, wrote_second = cache.commit_or_get("fp-1", {"open_ended_review_status": "ASSESSED", "marker": "b"})
    assert wrote_first is True
    assert wrote_second is False
    assert first["marker"] == "a"
    assert second["marker"] == "a"
