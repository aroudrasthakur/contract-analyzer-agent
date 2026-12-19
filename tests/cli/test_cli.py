"""CLI commands wired to the architecture-v2 review graph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from contract_analysis.cli import main
from contract_analysis.core.models import (
    AnalysisRunStatus,
    Confidence,
    ContractClassification,
    ContractType,
    FindingStatus,
    HumanReviewItem,
    IssueType,
    OverallStatus,
    Severity,
)
from contract_analysis.core.state import initial_review_state
from contract_analysis.reporting import build_report
from tests.human_review.review_fixtures import review_finding, termination_document
from tests.validation.conftest import record_for, sample_rule


def _completed_state(analysis_id: str = "cli-complete") -> dict[str, Any]:
    document = termination_document()
    finding = review_finding(
        "f_notice",
        document=document,
        quote="thirty (30) days",
        page_number=1,
        section_id="4.1",
        rule_id="LIF-01",
        status=FindingStatus.CLEAR,
        severity=Severity.NONE,
        title="Notice period stated",
        observation="A thirty-day notice period is stated.",
        reasoning="Section 4.1 states thirty days.",
    )
    state = initial_review_state(
        document,
        analysis_id=analysis_id,
        review_rules=[sample_rule("LIF-01")],
    )
    state["classification"] = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Fictional services terms.",
        evidence=[],
    )
    state["findings"] = {finding.finding_id: record_for(finding)}
    state["run_status"] = AnalysisRunStatus.COMPLETE
    state["final_report"] = build_report(state)
    return state


def _failed_state(analysis_id: str = "cli-failed") -> dict[str, Any]:
    document = termination_document()
    state = initial_review_state(document, analysis_id=analysis_id)
    state["run_status"] = AnalysisRunStatus.FAILED
    state["errors"] = ["ingestion failed: PdfParseError"]
    report = build_report(state)
    state["final_report"] = report.model_copy(
        update={"overall_analysis_status": OverallStatus.FAILED}
    )
    return state


def _review_item() -> HumanReviewItem:
    return HumanReviewItem(
        review_id="review_notice",
        related_finding_ids=["f_notice"],
        related_rule_ids=["LIF-01"],
        issue_type=IssueType.AMBIGUITY,
        title="Termination notice period",
        explanation="Two notice periods are stated for the same event.",
        evidence=[],
        related_sections=["4.1", "9.2"],
        alternative_interpretations=[
            "Thirty days controls.",
            "Ninety days controls.",
        ],
        implications="The effective termination date changes with the chosen reading.",
        recommended_action="Which notice period has been authorized?",
    )


def _awaiting_state(analysis_id: str = "cli-human") -> dict[str, Any]:
    document = termination_document()
    item = _review_item()
    state = initial_review_state(document, analysis_id=analysis_id)
    state["run_status"] = AnalysisRunStatus.AWAITING_HUMAN
    state["human_review_items"] = {item.review_id: item}
    state["observability_context"] = {
        "root_trace_id": "trace-v2-1",
        "root_run_id": "run-v2-1",
        "latest_trace_id": "trace-v2-1",
    }
    return state


@pytest.fixture
def mock_graph(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    calls: dict[str, Any] = {
        "start": [],
        "resume": [],
        "status": {},
        "pending": {},
        "interrupted": {},
        "metrics": {},
    }

    async def start_analysis(**kwargs):
        calls["start"].append(kwargs)
        analysis_id = kwargs["analysis_id"]
        result = calls.get("start_result")
        if callable(result):
            return result(kwargs)
        if isinstance(result, dict):
            payload = dict(result)
            payload["analysis_id"] = analysis_id
            return payload
        return _completed_state(analysis_id)

    async def resume_analysis(analysis_id, decisions, **kwargs):
        calls["resume"].append(
            {"analysis_id": analysis_id, "decisions": decisions, **kwargs}
        )
        result = calls.get("resume_result")
        if callable(result):
            return result(analysis_id, decisions)
        if isinstance(result, dict):
            return result
        return _completed_state(analysis_id)

    async def get_analysis_status(analysis_id, *, settings):
        return calls["status"].get(analysis_id)

    async def get_pending_human_review_items(analysis_id, *, settings):
        return list(calls["pending"].get(analysis_id) or [])

    async def is_review_interrupted(analysis_id, *, settings):
        return bool(calls["interrupted"].get(analysis_id))

    async def get_analysis_report(analysis_id, *, settings):
        state = calls["status"].get(analysis_id) or {}
        return state.get("final_report")

    async def get_analysis_metrics(analysis_id, *, settings):
        return dict(calls["metrics"].get(analysis_id) or {})

    monkeypatch.setattr("contract_analysis.cli.start_analysis", start_analysis)
    monkeypatch.setattr("contract_analysis.cli.resume_analysis", resume_analysis)
    monkeypatch.setattr("contract_analysis.cli.get_analysis_status", get_analysis_status)
    monkeypatch.setattr(
        "contract_analysis.cli.get_pending_human_review_items",
        get_pending_human_review_items,
    )
    monkeypatch.setattr("contract_analysis.cli.is_review_interrupted", is_review_interrupted)
    monkeypatch.setattr("contract_analysis.cli.get_analysis_report", get_analysis_report)
    monkeypatch.setattr("contract_analysis.cli.get_analysis_metrics", get_analysis_metrics)
    return calls


def test_cli_does_not_import_removed_orchestration() -> None:
    import contract_analysis.cli as cli

    source = Path(cli.__file__).read_text(encoding="utf-8")
    forbidden = (
        "compile_analysis_graph",
        "RuntimeAdapter",
        "initial_execution_budget",
        "clear_analysis_thread",
        "contract_analysis.planning",
        "contract_analysis.retrieval",
        "contract_analysis_embedding_model",
    )
    for token in forbidden:
        assert token not in source


def test_parser_rejects_removed_fresh_flag(cli_env, pdf_path) -> None:
    with pytest.raises(SystemExit):
        main(["analyze", str(pdf_path), "--fresh"])


def test_help_omits_removed_budget_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["analyze", "--help"])
    help_text = capsys.readouterr().out
    for flag in (
        "--fresh",
        "embedding",
        "retrieval",
        "planning",
        "UNLIMITED_EXECUTION",
    ):
        assert flag not in help_text


def test_analyze_success_prints_report(
    cli_env, pdf_path, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["analyze", str(pdf_path), "--analysis-id", "cli-complete"])
    captured = capsys.readouterr()
    assert code == 0
    assert mock_graph["start"]
    assert mock_graph["start"][0]["analysis_id"] == "cli-complete"
    assert mock_graph["start"][0]["interactive"] is True
    assert "CONTRACT ANALYSIS REPORT" in captured.out
    assert "full extracted contract text" in captured.err
    assert "Embeddings=" not in captured.err


def test_analyze_json_is_machine_readable(
    cli_env, pdf_path, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        ["analyze", str(pdf_path), "--analysis-id", "cli-json", "--format", "json"]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["report"]["analysis_id"] == "cli-json" or payload.get("analysis_id") == "cli-json"
    assert "Starting analysis" not in captured.out
    assert "LangSmith" not in captured.out


def test_analyze_missing_file(cli_env, tmp_path, mock_graph, capsys) -> None:
    missing = tmp_path / "missing.pdf"
    code = main(["analyze", str(missing)])
    captured = capsys.readouterr()
    assert code == 2
    assert mock_graph["start"] == []
    assert "not found" in captured.err


def test_analyze_unsupported_suffix(cli_env, tmp_path, mock_graph, capsys) -> None:
    path = tmp_path / "contract.txt"
    path.write_text("not a pdf", encoding="utf-8")
    code = main(["analyze", str(path)])
    captured = capsys.readouterr()
    assert code == 2
    assert mock_graph["start"] == []
    assert "Unsupported input" in captured.err


def test_analyze_unreadable_graph_failure(
    cli_env, pdf_path, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_graph["start_result"] = _failed_state("cli-failed")
    code = main(["analyze", str(pdf_path), "--analysis-id", "cli-failed"])
    captured = capsys.readouterr()
    assert code == 1
    assert "FAILED" in captured.out or "FAILED" in captured.err
    assert "ingestion failed" in captured.err


def test_analyze_refuses_existing_analysis(
    cli_env, pdf_path, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_graph["status"]["cli-complete"] = _completed_state("cli-complete")
    code = main(["analyze", str(pdf_path), "--analysis-id", "cli-complete"])
    captured = capsys.readouterr()
    assert code == 2
    assert mock_graph["start"] == []
    assert "already exists" in captured.err


def test_noninteractive_interrupt_preserves_pending_state(
    cli_env, pdf_path, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    item = _review_item()
    mock_graph["start_result"] = _awaiting_state("cli-human")
    mock_graph["pending"]["cli-human"] = [item]
    code = main(
        [
            "analyze",
            str(pdf_path),
            "--analysis-id",
            "cli-human",
            "--non-interactive",
            "--format",
            "json",
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == 0
    assert mock_graph["resume"] == []
    assert payload["pending_human_review"] is True
    assert payload["complete"] is False
    assert payload["analysis_id"] == "cli-human"
    assert payload["review_items"]
    assert payload["run_status"] == "AWAITING_HUMAN"
    assert "CONTRACT ANALYSIS REPORT" not in captured.out


def test_interactive_interrupt_collects_decision_and_resumes(
    cli_env,
    pdf_path,
    mock_graph,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    item = _review_item()
    mock_graph["start_result"] = _awaiting_state("cli-human")
    mock_graph["pending"]["cli-human"] = [item]
    mock_graph["resume_result"] = _completed_state("cli-human")
    answers = iter(
        [
            "1",
            "reviewer-cli",
            "Counsel confirmed thirty days.",
            "1",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    code = main(["analyze", str(pdf_path), "--analysis-id", "cli-human"])
    captured = capsys.readouterr()
    assert code == 0
    assert mock_graph["resume"]
    decision = mock_graph["resume"][0]["decisions"][0]
    assert decision["decision_type"] == "ACCEPT_INTERPRETATION"
    assert decision["selected_interpretation"] == "Thirty days controls."
    assert decision["reviewer"] == "reviewer-cli"
    assert "CONTRACT ANALYSIS REPORT" in captured.out
    assert "Termination notice period" in captured.err


def test_resume_after_process_exit(
    cli_env, mock_graph, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    item = _review_item()
    mock_graph["status"]["cli-human"] = _awaiting_state("cli-human")
    mock_graph["pending"]["cli-human"] = [item]
    mock_graph["interrupted"]["cli-human"] = True
    mock_graph["resume_result"] = _completed_state("cli-human")
    answers = iter(["3", "reviewer-cli", "Leave open."])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    code = main(["resume", "cli-human"])
    captured = capsys.readouterr()
    assert code == 0
    assert mock_graph["start"] == []
    assert mock_graph["resume"][0]["decisions"][0]["decision_type"] == "LEAVE_UNRESOLVED"
    assert "CONTRACT ANALYSIS REPORT" in captured.out


def test_resume_noninteractive_does_not_auto_resume(
    cli_env, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_graph["status"]["cli-human"] = _awaiting_state("cli-human")
    mock_graph["pending"]["cli-human"] = [_review_item()]
    mock_graph["interrupted"]["cli-human"] = True
    code = main(["resume", "cli-human", "--non-interactive", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert mock_graph["resume"] == []
    assert payload["pending_human_review"] is True
    assert payload["analysis_id"] == "cli-human"


def test_resume_completed_analysis_reports_state(
    cli_env, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_graph["status"]["cli-complete"] = _completed_state("cli-complete")
    code = main(["resume", "cli-complete"])
    captured = capsys.readouterr()
    assert code == 0
    assert mock_graph["resume"] == []
    assert "not awaiting human review" in captured.err
    assert "CONTRACT ANALYSIS REPORT" in captured.out


def test_status_existing_analysis(cli_env, mock_graph, capsys: pytest.CaptureFixture[str]) -> None:
    mock_graph["status"]["cli-human"] = _awaiting_state("cli-human")
    mock_graph["pending"]["cli-human"] = [_review_item()]
    code = main(["status", "cli-human"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["analysis_id"] == "cli-human"
    assert payload["run_status"] == "AWAITING_HUMAN"
    assert payload["document_id"]
    assert payload["pending_human_review_items"]
    assert payload["observability_context"]["root_trace_id"] == "trace-v2-1"


def test_unknown_analysis_identifier(cli_env, mock_graph, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["status", "missing-id"])
    captured = capsys.readouterr()
    assert code == 2
    assert "No analysis found" in captured.err
    code = main(["metrics", "missing-id"])
    assert code == 2
    code = main(["resume", "missing-id"])
    assert code == 2


def test_metrics_retrieval_preserves_unknown_tokens(
    cli_env, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    mock_graph["status"]["cli-complete"] = _completed_state("cli-complete")
    mock_graph["metrics"]["cli-complete"] = {
        "analysis_id": "cli-complete",
        "document_id": termination_document().document_id,
        "run_status": "COMPLETE",
        "architecture_version": "2",
        "llm_requests": 2,
        "review_agent_iterations": 2,
        "langgraph_node_executions": 9,
        "tool_calls": 1,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "tokens_unknown": True,
        "active_execution_seconds": 1.25,
        "human_waiting_seconds": 4.5,
        "estimated_cost_usd": None,
        "execution_metrics": {"llm_calls": 2, "tool_calls": 1},
    }
    code = main(["metrics", "cli-complete"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["model_calls"] == 2
    assert payload["agent_iterations"] == 2
    assert payload["graph_steps"] == 9
    assert payload["tool_calls"] == 1
    assert payload["token_usage"]["tokens_unknown"] is True
    assert payload["token_usage"]["total_tokens"] is None
    assert payload["processing_duration_seconds"] == 1.25
    assert payload["human_waiting_seconds"] == 4.5
    assert payload["estimated_cost_usd"] is None
    assert payload["cost_unknown"] is True


def test_langsmith_disabled_startup(
    cli_env, pdf_path, mock_graph, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["analyze", str(pdf_path), "--analysis-id", "cli-complete"])
    captured = capsys.readouterr()
    assert code == 0
    assert "LangSmith tracing enabled" not in captured.err
    assert "CONTRACT_ANALYSIS_TRACE_CONTENT=true" not in captured.err


def test_analyze_writes_output_file(
    cli_env, pdf_path, mock_graph, tmp_path: Path
) -> None:
    output = tmp_path / "report.txt"
    code = main(
        [
            "analyze",
            str(pdf_path),
            "--analysis-id",
            "cli-complete",
            "--output",
            str(output),
        ]
    )
    assert code == 0
    assert output.is_file()
    assert "CONTRACT ANALYSIS REPORT" in output.read_text(encoding="utf-8")


def test_company_policy_is_passed_to_graph(
    cli_env, pdf_path, mock_graph, tmp_path: Path
) -> None:
    policy = tmp_path / "policy.yaml"
    policy.write_text(
        "\n".join(
            [
                "policies:",
                "  - policy_id: POL-NOTICE",
                "    name: Notice period",
                "    assigned_agent: LIFECYCLE",
                "    applicable_contract_types:",
                "      - SERVICE_AGREEMENT",
                "    criteria:",
                "      - Termination notice must be stated.",
                "    evaluation_type: semantic",
                "    rationale: Lifecycle review.",
                "    severity: MEDIUM",
            ]
        ),
        encoding="utf-8",
    )
    code = main(
        [
            "analyze",
            str(pdf_path),
            "--analysis-id",
            "cli-policy",
            "--company-policy",
            str(policy),
        ]
    )
    assert code == 0
    assert mock_graph["start"][0]["company_policy_path"] == str(policy)
    assert mock_graph["start"][0]["company_policies"]
