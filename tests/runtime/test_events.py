"""JSONL logger redaction tests."""

from __future__ import annotations

import json
from pathlib import Path

from contract_analysis.runtime.events import JsonlEventLogger


def test_sensitive_fields_redacted(tmp_path: Path) -> None:
    log_path = tmp_path / "trace.jsonl"
    logger = JsonlEventLogger(
        log_path, analysis_id="analysis", thread_id="analysis"
    )
    logger.emit(
        "llm_invoked",
        component="test",
        metadata={
            "prompt": "Payment shall be due within thirty days.",
            "api_key": "sk-supersecretvalue",
            "note": "short",
        },
    )
    line = log_path.read_text(encoding="utf-8").strip()
    payload = json.loads(line)
    assert payload["metadata"]["api_key"] == "***"
    assert payload["metadata"]["prompt"] == "***"
    assert "sk-supersecretvalue" not in line


def test_revised_events_include_correlation_and_operation(tmp_path: Path) -> None:
    log_path = tmp_path / "trace.jsonl"
    logger = JsonlEventLogger(log_path, analysis_id="analysis", thread_id="thread")
    logger.set_correlation(
        {
            "document_hash": "ab" * 32,
            "architecture_version": "2",
            "git_commit": "deadbeef",
            "model": "gpt-4.1-mini",
            "rulebook_version": "general-27",
            "policy_version": "POL-1",
            "current_operation": "review_agent",
            "execution_status": "in_progress",
            "agent_iteration": 3,
        }
    )
    logger.emit(
        "tool_completed",
        component="tools",
        operation="tool_execution",
        duration_ms=4.2,
        status="success",
        metadata={"tool_name": "calculate", "tool_call_id": "c1"},
    )
    payload = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert payload["operation"] == "tool_execution"
    assert payload["document_hash"] == "ab" * 32
    assert payload["architecture_version"] == "2"
    assert payload["model"] == "gpt-4.1-mini"
    assert payload["iteration"] == 3
    assert payload["duration_ms"] == 4.2
    assert payload["status"] == "success"
    assert "timestamp" in payload