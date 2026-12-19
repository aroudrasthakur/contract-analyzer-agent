"""Activity events derived from local JSONL logs and checkpoint state."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

_ACTIVITY = {
    "analysis_started": "Analysis started.",
    "node_started": None,
    "node_completed": None,
    "llm_invoked": "Reviewing contract.",
    "llm_completed": "Review model response received.",
    "tool_invoked": "Inspecting source text or running a calculation.",
    "tool_completed": "Tool execution finished.",
    "calculator_invoked": "Checking financial calculation.",
    "calculator_completed": "Calculation finished.",
    "page_lookup": "Inspecting an original page.",
    "exact_text_lookup": "Looking up contractual language.",
    "citation_validation_completed": "Validating supporting quotations.",
    "coverage_validation_completed": "Checking rule coverage.",
    "finding_reassessed": "Reassessing findings.",
    "human_review_requested": "Awaiting human review.",
    "human_review_resumed": "Human decision recorded; review resumed.",
    "report_generated": "Generating report.",
    "analysis_completed": "Analysis completed.",
    "graph_recursion_exceeded": "Execution stopped at the graph recursion limit.",
}

_NODE_LABELS = {
    "parse_document": "Reading document.",
    "initialize_review": "Preparing review.",
    "review_agent": "Reviewing contract.",
    "execute_tools": "Running calculations or inspecting evidence.",
    "validate_review": "Validating findings.",
    "prepare_human_review": "Preparing human review.",
    "human_review_interrupt": "Awaiting human review.",
    "record_human_decisions": "Recording human decisions.",
    "generate_report": "Generating report.",
}


def _safe_event(raw: dict[str, Any]) -> dict[str, Any] | None:
    event_type = str(raw.get("event_type") or "")
    component = str(raw.get("component") or raw.get("operation") or "")
    message = _ACTIVITY.get(event_type)
    if event_type in {"node_started", "node_completed"}:
        message = _NODE_LABELS.get(component) or _NODE_LABELS.get(str(raw.get("operation") or ""))
        if event_type == "node_completed" and message:
            message = message.rstrip(".") + " finished."
    if not message:
        return None
    return {
        "timestamp": raw.get("timestamp"),
        "event_type": event_type,
        "operation": component or raw.get("operation"),
        "iteration": raw.get("iteration"),
        "status": raw.get("status") or raw.get("execution_status"),
        "message": message,
    }


def read_activity(log_path: Path, analysis_id: str, *, after: int = 0) -> tuple[list[dict[str, Any]], int]:
    if not log_path.is_file():
        return [], after
    events: list[dict[str, Any]] = []
    offset = 0
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            offset += 1
            if offset <= after:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(raw, dict):
                continue
            if str(raw.get("analysis_id") or "") != analysis_id:
                continue
            item = _safe_event(raw)
            if item:
                events.append(item)
    return events, offset


def iter_activity(log_path: Path, analysis_id: str) -> Iterator[dict[str, Any]]:
    events, _ = read_activity(log_path, analysis_id, after=0)
    yield from events
