"""JSONL structured event logging."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from contract_analysis.observability.tracer import current_correlation

_EVENT_TYPES = frozenset(
    {
        "analysis_started",
        "node_started",
        "node_completed",
        "node_failed",
        "llm_invoked",
        "llm_completed",
        "llm_failed",
        "llm_state_effect",
        "calculator_invoked",
        "finding_created",
        "finding_revised",
        "citation_validation_failed",
        "coverage_validation_failed",
        "human_review_requested",
        "human_review_resumed",
        "report_generated",
        "analysis_completed",
        "guardrail_blocked",
        "trace_event",
        "observability_degraded",
        "tool_invoked",
        "tool_completed",
        "tool_failed",
        "page_lookup",
        "exact_text_lookup",
        "calculator_completed",
        "validation_started",
        "validation_completed",
        "citation_validation_completed",
        "coverage_validation_completed",
        "structured_output_validated",
        "review_agent_invoked",
        "finding_reassessed",
        "metrics_checkpointed",
        "graph_recursion_exceeded",
    }
)

_ERROR_EVENTS = frozenset({"node_failed", "llm_failed", "tool_failed"})
_WARNING_EVENTS = frozenset(
    {
        "guardrail_blocked",
        "coverage_validation_failed",
        "citation_validation_failed",
        "observability_degraded",
    }
)
SEVERITIES = frozenset({"DEBUG", "INFO", "WARNING", "ERROR"})


def default_severity(event_type: str, status: str | None) -> str:
    if event_type in _ERROR_EVENTS:
        return "WARNING" if status == "retryable" else "ERROR"
    if event_type in _WARNING_EVENTS:
        return "WARNING"
    if status in {"failed", "error"}:
        return "ERROR"
    return "INFO"

_SENSITIVE_KEY_RE = re.compile(
    r"(api[_-]?key|secret|password|token|authorization|prompt|quote|contract|reviewer)",
    re.IGNORECASE,
)
_BEARER_RE = re.compile(r"Bearer\s+[A-Za-z0-9._-]+", re.IGNORECASE)
_SK_RE = re.compile(r"\bsk-[A-Za-z0-9]{8,}\b")
_LONG_TEXT_THRESHOLD = 256


def _redact_value(key: str, value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _redact_value(k, v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(key, item) for item in value]
    if isinstance(value, str):
        if _SENSITIVE_KEY_RE.search(key):
            return "***"
        sanitized = _SK_RE.sub("***", _BEARER_RE.sub("Bearer ***", value))
        if len(sanitized) > _LONG_TEXT_THRESHOLD:
            return f"<redacted len={len(sanitized)}>"
        return sanitized
    return value


class JsonlEventLogger:
    """Append-only JSONL logger with redaction rules."""

    def __init__(
        self,
        log_path: Path,
        *,
        analysis_id: str,
        thread_id: str,
    ) -> None:
        self._path = log_path
        self._analysis_id = analysis_id
        self._thread_id = thread_id
        self._lock = Lock()
        self._correlation: dict[str, Any] = {}
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def set_correlation(self, correlation: dict[str, Any] | None) -> None:
        """Attach analysis-level identifiers to subsequent events."""
        self._correlation = dict(correlation or {})

    @property
    def path(self) -> Path:
        return self._path

    def emit(
        self,
        event_type: str,
        *,
        component: str | None = None,
        agent_role: str | None = None,
        task_id: str | None = None,
        iteration: int | None = None,
        duration_ms: float | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        status: str | None = None,
        error_category: str | None = None,
        metadata: dict[str, Any] | None = None,
        severity: str | None = None,
        finding_id: str | None = None,
        review_id: str | None = None,
        operation: str | None = None,
        total_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        if event_type not in _EVENT_TYPES:
            raise ValueError(f"unsupported event type: {event_type}")
        resolved_severity = severity if severity in SEVERITIES else default_severity(
            event_type, status
        )
        span_correlation = current_correlation()
        stored = self._correlation
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "severity": resolved_severity,
            "analysis_id": self._analysis_id,
            "thread_id": self._thread_id,
            "trace_id": span_correlation.get("trace_id"),
            "run_id": span_correlation.get("run_id"),
            "event_type": event_type,
            "component": component,
            "agent_role": agent_role,
            "task_id": task_id,
            "finding_id": finding_id,
            "review_id": review_id,
            "iteration": iteration if iteration is not None else stored.get("agent_iteration"),
            "duration_ms": duration_ms,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cached_input_tokens": cached_input_tokens,
            "reasoning_tokens": reasoning_tokens,
            "status": status,
            "error_category": error_category,
            "operation": operation or stored.get("current_operation"),
            "document_hash": stored.get("document_hash"),
            "architecture_version": stored.get("architecture_version"),
            "git_commit": stored.get("git_commit"),
            "model": stored.get("model"),
            "rulebook_version": stored.get("rulebook_version"),
            "policy_version": stored.get("policy_version"),
            "execution_status": stored.get("execution_status") or status,
        }
        if metadata:
            payload["metadata"] = metadata
        redacted = _redact_value("event", payload)
        line = json.dumps(redacted, default=str, ensure_ascii=False)
        with self._lock:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")