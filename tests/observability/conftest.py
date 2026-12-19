"""Observability fixtures: an in-memory LangSmith client (no network)."""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from contract_analysis.core.config import Settings
from contract_analysis.observability import AnalysisTracer, ObservabilitySettings, create_tracer

PARTY_A = "Zephyrine Holdings"
PARTY_B = "Quillmoor Logistics"
AMOUNT = "$48,215.37"
CLAUSE = (
    f"1. Parties. {PARTY_A} and {PARTY_B} enter this Services Agreement. "
    f"Fees of {AMOUNT} shall be due within thirty (30) days of invoice."
)
SENSITIVE_STRINGS = (PARTY_A, PARTY_B, AMOUNT, "48,215", "thirty (30) days of invoice")


class FakeLangSmithClient:
    """Records ``create_run`` / ``update_run`` / ``create_feedback`` calls in memory."""

    def __init__(self, *, fail: bool = False, fail_feedback: bool = False) -> None:
        self.fail = fail
        self.fail_feedback = fail_feedback
        self.created: list[dict[str, Any]] = []
        self.updated: list[dict[str, Any]] = []
        self.feedback: list[dict[str, Any]] = []
        self.flush_calls = 0
        self._lock = threading.Lock()

    def create_run(self, **kwargs: Any) -> None:
        if self.fail:
            raise ConnectionError("simulated LangSmith outage")
        with self._lock:
            self.created.append(copy.deepcopy(kwargs))

    def update_run(self, run_id: Any, **kwargs: Any) -> None:
        if self.fail:
            raise ConnectionError("simulated LangSmith outage")
        with self._lock:
            self.updated.append(copy.deepcopy({"run_id": run_id, **kwargs}))

    def create_feedback(self, **kwargs: Any) -> None:
        if self.fail or self.fail_feedback:
            raise ConnectionError("simulated LangSmith outage")
        with self._lock:
            self.feedback.append(copy.deepcopy(kwargs))

    def flush(self, timeout: float | None = None) -> None:
        self.flush_calls += 1

    @property
    def runs(self) -> dict[str, dict[str, Any]]:
        """Merged view keyed by run id (create + final update)."""
        merged: dict[str, dict[str, Any]] = {}
        for created in self.created:
            run_id = str(created["id"])
            merged[run_id] = {
                "id": run_id,
                "name": created["name"],
                "run_type": created.get("run_type"),
                "parent_run_id": str(created["parent_run_id"]) if created.get("parent_run_id") else None,
                "trace_id": str(created["trace_id"]),
                "inputs": created.get("inputs") or {},
                "outputs": {},
                "metadata": dict((created.get("extra") or {}).get("metadata") or {}),
                "tags": list(created.get("tags") or []),
                "start_time": created.get("start_time"),
                "end_time": None,
                "error": None,
                "updates": 0,
            }
        for update in self.updated:
            run = merged.setdefault(str(update["run_id"]), {"id": str(update["run_id"]), "metadata": {}})
            run["updates"] = run.get("updates", 0) + 1
            run["outputs"] = update.get("outputs") or {}
            run["end_time"] = update.get("end_time")
            run["error"] = update.get("error")
            run["status"] = update.get("status")
            run["metadata"].update((update.get("extra") or {}).get("metadata") or {})
            if update.get("usage_metadata") is not None:
                run["usage_metadata"] = update.get("usage_metadata")
            extra_usage = (update.get("extra") or {}).get("usage_metadata")
            if extra_usage is not None:
                run["usage_metadata"] = extra_usage
        return merged

    def by_name(self, name: str) -> list[dict[str, Any]]:
        return [r for r in self.runs.values() if r.get("name") == name]

    def one(self, name: str) -> dict[str, Any]:
        found = self.by_name(name)
        assert len(found) == 1, (name, len(found), sorted({r["name"] for r in self.runs.values()}))
        return found[0]

    def children(self, run: dict[str, Any]) -> list[dict[str, Any]]:
        return [r for r in self.runs.values() if r.get("parent_run_id") == run["id"]]

    def serialized(self) -> str:
        return json.dumps(
            {"created": self.created, "updated": self.updated, "feedback": self.feedback},
            default=str,
        )


def obs_settings(
    *, enabled: bool = True, content: bool = False, api_key: str = "lsv2_pt_fake_test_key_0000"
) -> ObservabilitySettings:
    return ObservabilitySettings.from_env(
        {
            "LANGSMITH_TRACING": "true" if enabled else "false",
            "LANGSMITH_API_KEY": api_key,
            "LANGSMITH_PROJECT": "contract-analysis-tests",
            "CONTRACT_ANALYSIS_TRACE_CONTENT": "true" if content else "false",
        }
    )


def make_tracer(client: Any | None = None, *, content: bool = False) -> AnalysisTracer:
    return create_tracer(obs_settings(content=content), client=client or FakeLangSmithClient())


@pytest.fixture
def fake_client() -> FakeLangSmithClient:
    return FakeLangSmithClient()


@pytest.fixture
def app_settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-observability-key",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
        }
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_pdf(path: Path, text: str = CLAUSE) -> Path:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    path.write_bytes(doc.tobytes())
    doc.close()
    return path
