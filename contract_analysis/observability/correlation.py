"""JSON-safe trace correlation that survives human-review pauses and resume."""

from __future__ import annotations

import subprocess
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.core.models import ARCHITECTURE_VERSION

CORRELATION_KEY = "correlation"
METRICS_SNAPSHOT_KEY = "metrics_snapshot"


class CorrelationRecord(BaseModel):
    """Checkpoint-safe identifiers attached to traces and local events."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str
    thread_id: str
    document_hash: str | None = None
    architecture_version: str = ARCHITECTURE_VERSION
    git_commit: str | None = None
    model: str | None = None
    rulebook_version: str | None = None
    policy_version: str | None = None
    agent_iteration: int | None = None
    current_operation: str | None = None
    execution_status: str | None = None
    root_trace_id: str | None = None
    root_run_id: str | None = None
    latest_trace_id: str | None = None
    latest_run_id: str | None = None
    continuation_of_trace_id: str | None = None
    continuation_of_run_id: str | None = None
    trace_ids: list[str] = Field(default_factory=list)
    human_review_requested_at: str | None = None
    exported_to_langsmith: bool = False
    langsmith_project: str | None = None
    tracing_status: str | None = None
    trace_content_mode: str | None = None

    def as_json(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def as_metadata(self) -> dict[str, Any]:
        """Trace metadata without reviewer identity or contract content."""
        data = self.as_json()
        return {key: value for key, value in data.items() if value is not None}


def git_commit_id(*, cwd: str | None = None) -> str | None:
    """Return HEAD when the process is inside a git checkout; otherwise ``None``."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    commit = (result.stdout or "").strip()
    return commit or None


def policy_version_from_policies(policies: Any) -> str | None:
    """Stable policy identifier list when a company policy file was supplied."""
    if not policies:
        return None
    ids: list[str] = []
    for item in policies:
        policy_id = getattr(item, "policy_id", None)
        if policy_id is None and isinstance(item, Mapping):
            policy_id = item.get("policy_id")
        if policy_id:
            ids.append(str(policy_id))
    if not ids:
        return "supplied"
    return ",".join(sorted(dict.fromkeys(ids)))


def merge_correlation(
    previous: Mapping[str, Any] | None,
    update: CorrelationRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Merge correlation into a JSON-safe observability_context dict."""
    ctx: dict[str, Any] = dict(previous or {})
    incoming = update.as_json() if isinstance(update, CorrelationRecord) else dict(update)
    existing = dict(ctx.get(CORRELATION_KEY) or {})
    for key, value in incoming.items():
        if value is None and key in existing:
            continue
        existing[key] = value
    ctx[CORRELATION_KEY] = existing
    for key in (
        "analysis_id",
        "thread_id",
        "document_hash",
        "architecture_version",
        "git_commit",
        "model",
        "rulebook_version",
        "policy_version",
        "root_trace_id",
        "root_run_id",
        "latest_trace_id",
        "latest_run_id",
        "trace_ids",
        "human_review_requested_at",
        "exported_to_langsmith",
        "langsmith_project",
        "trace_content_mode",
    ):
        if existing.get(key) is not None:
            ctx[key] = existing[key]
    if existing.get("document_hash") and not ctx.get("document_id"):
        ctx["document_id"] = existing["document_hash"]
    return ctx


def correlation_from_context(context: Mapping[str, Any] | None) -> CorrelationRecord | None:
    if not context:
        return None
    raw = context.get(CORRELATION_KEY) if isinstance(context, Mapping) else None
    payload = dict(raw) if isinstance(raw, Mapping) else {}
    if not payload:
        analysis_id = context.get("analysis_id")
        thread_id = context.get("thread_id")
        if not analysis_id or not thread_id:
            return None
        payload = {
            "analysis_id": analysis_id,
            "thread_id": thread_id,
            "document_hash": context.get("document_hash") or context.get("document_id"),
            "root_trace_id": context.get("root_trace_id"),
            "root_run_id": context.get("root_run_id"),
            "latest_trace_id": context.get("latest_trace_id"),
            "latest_run_id": context.get("latest_run_id"),
            "trace_ids": list(context.get("trace_ids") or []),
            "human_review_requested_at": context.get("human_review_requested_at"),
            "exported_to_langsmith": bool(context.get("exported_to_langsmith")),
            "langsmith_project": context.get("langsmith_project"),
            "trace_content_mode": context.get("trace_content_mode"),
        }
    try:
        return CorrelationRecord.model_validate(payload)
    except Exception:  # noqa: BLE001 - corrupt checkpoint data must not crash resume
        return None
