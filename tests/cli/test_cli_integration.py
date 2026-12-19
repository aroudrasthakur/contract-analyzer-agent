"""Focused CLI integration against the v2 graph with a mocked review model."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contract_analysis.cli import main
from contract_analysis.runtime.context import ReviewRuntime
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    complete_review_payload,
    write_contract_pdf,
)


def _install_fake_model(monkeypatch: pytest.MonkeyPatch, model: FakeReviewModel) -> None:
    original = ReviewRuntime.from_settings

    def wrapped(settings, **kwargs):
        kwargs["review_model"] = model
        return original(settings, **kwargs)

    monkeypatch.setattr(
        "contract_analysis.graph.execution.ReviewRuntime.from_settings",
        wrapped,
    )


def test_cli_analyze_runs_v2_graph_with_mocked_model(
    cli_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    _install_fake_model(monkeypatch, model)
    code = main(
        [
            "analyze",
            str(pdf_path),
            "--analysis-id",
            "cli-integration",
            "--non-interactive",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    report = payload.get("report", payload)
    assert report["analysis_id"] == "cli-integration"
    assert report["overall_analysis_status"] in {
        "COMPLETE",
        "COMPLETE_WITH_UNRESOLVED_ISSUES",
        "INCOMPLETE",
    }
    assert (tmp_path / "checkpoints.v2.sqlite").exists()
    assert model.calls

    status_code = main(["status", "cli-integration"])
    status_payload = json.loads(capsys.readouterr().out)
    assert status_code == 0
    assert status_payload["analysis_id"] == "cli-integration"
    assert status_payload["has_report"] is True

    metrics_code = main(["metrics", "cli-integration"])
    metrics_payload = json.loads(capsys.readouterr().out)
    assert metrics_code == 0
    assert metrics_payload["analysis_id"] == "cli-integration"
    assert "token_usage" in metrics_payload
