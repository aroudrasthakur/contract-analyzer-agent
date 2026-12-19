"""CLI and API produce equivalent mocked analysis results."""

from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from contract_analysis.api.app import create_app
from contract_analysis.cli import _analyze
from contract_analysis.core.config import Settings
from contract_analysis.runtime.context import ReviewRuntime
from tests.api.test_api import _wait_for_status
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    complete_review_payload,
    write_contract_pdf,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-parity-key",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        }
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


@pytest.mark.asyncio
async def test_cli_and_api_parity_with_identical_mocked_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-parity-key")
    monkeypatch.setenv("CONTRACT_ANALYSIS_DB_PATH", str(tmp_path / "cli" / "checkpoints.sqlite"))
    monkeypatch.setenv("CONTRACT_ANALYSIS_LOG_PATH", str(tmp_path / "cli" / "trace.jsonl"))
    monkeypatch.setenv("CONTRACT_ANALYSIS_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    (tmp_path / "cli").mkdir()
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    payload = complete_review_payload()

    cli_model = FakeReviewModel([assistant_json(payload)])
    original_from_settings = ReviewRuntime.from_settings
    _install_fake_model(monkeypatch, cli_model)
    code = await _analyze(
        Namespace(
            pdf_path=str(pdf_path),
            company_policy=None,
            analysis_id="cli-parity",
            non_interactive=True,
            format="json",
            output=None,
            force_fresh=False,
        )
    )
    captured = capsys.readouterr()
    assert code == 0
    cli_payload = json.loads(captured.out)
    cli_report = cli_payload.get("report", cli_payload)
    monkeypatch.setattr(
        "contract_analysis.graph.execution.ReviewRuntime.from_settings",
        original_from_settings,
    )

    api_dir = tmp_path / "api"
    api_dir.mkdir()
    api_model = FakeReviewModel([assistant_json(payload)])
    app = create_app(settings=_settings(api_dir), review_model=api_model)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/api/analyses",
            files={"contract": ("services.pdf", pdf_path.read_bytes(), "application/pdf")},
        )
        assert created.status_code == 200
        analysis_id = created.json()["analysis_id"]
        state = await _wait_for_status(client, analysis_id, {"COMPLETE", "INCOMPLETE", "FAILED"})
        report_response = await client.get(f"/api/analyses/{analysis_id}/report")
        assert report_response.status_code == 200
        api_report = report_response.json()["view"]["report"]

    assert cli_report["overall_analysis_status"] == api_report["overall_analysis_status"]
    assert cli_report["analysis_fingerprint"] == api_report["analysis_fingerprint"]
    assert {item["title"] for item in cli_report.get("verified_findings") or []} == {
        item["title"] for item in api_report.get("verified_findings") or []
    }
    assert len(cli_report.get("criterion_coverage") or []) == len(api_report.get("criterion_coverage") or [])
    assert state["run_status"] == "COMPLETE"
    assert len(cli_model.calls) == 1
    assert len(api_model.calls) == 1
