"""Evaluation runner tests. No live model calls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contract_analysis.cli import main
from contract_analysis.evaluation.runner import (
    agreement_across_runs,
    baseline_metric_catalog,
    jaccard,
    write_pre_refactor_baseline_snapshot,
)


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    env = {
        "OPENAI_API_KEY": "sk-test-eval-key",
        "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
        "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
        "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
        "LANGSMITH_TRACING": "false",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return env


def test_jaccard_empty_sets_are_one() -> None:
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, {"a"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0


def test_baseline_catalog_marks_criterion_coverage_unavailable() -> None:
    catalog = baseline_metric_catalog(architecture="baseline")
    assert "criterion_evaluation_coverage_rate" in catalog["unavailable_metrics"]
    assert catalog["billable_runs_are_user_initiated"] is True


def test_agreement_requires_two_runs() -> None:
    result = agreement_across_runs([{"finding_keys": ["FIN-01:CLEAR:fee"]}])
    assert result["finding_jaccard"] is None


def test_evaluate_baseline_requires_existing_pdf(cli_env, tmp_path: Path, capsys) -> None:
    missing = tmp_path / "missing.pdf"
    code = main(["evaluate-baseline", str(missing)])
    assert code == 2
    err = capsys.readouterr().err
    assert "not found" in err.lower() or "Contract file not found" in err


def test_baseline_snapshot_records_unavailable_metrics(tmp_path: Path) -> None:
    path = write_pre_refactor_baseline_snapshot(
        backend_tests="256 passed",
        frontend_tests="9 passed",
        output_path=tmp_path / "baseline.json",
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["live_analysis_metrics"] is None
    assert "criterion_evaluation_coverage_rate" in payload["metric_catalog"]["unavailable_metrics"]
    assert payload["backend_tests"] == "256 passed"
