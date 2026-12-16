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