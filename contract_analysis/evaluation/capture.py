"""Capture initial, pre-human, and final review outputs from public state."""

from __future__ import annotations

from typing import Any, Mapping


def _dump(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _dump(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_dump(item) for item in value]
    if hasattr(value, "value"):
        return value.value
    return value


def findings_from_state(state: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not state:
        return []
    records = state.get("findings") or {}
    collected: list[dict[str, Any]] = []
    if isinstance(records, Mapping):
        for record in records.values():
            current = record.get("current") if isinstance(record, Mapping) else getattr(record, "current", None)
            if current is not None:
                collected.append(_dump(current))
    report = state.get("final_report")
    if not collected and report is not None:
        collected = []
        report_data = _dump(report)
        for key in (
            "financial_findings",
            "obligations_findings",
            "legal_risk_findings",
            "lifecycle_findings",
            "completeness_findings",
            "verified_findings",
            "unresolved_findings",
        ):
            collected.extend(report_data.get(key) or [])
    return collected


def initial_findings_from_history(state: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Return the earliest stored revision of each finding when history exists."""
    if not state:
        return []
    records = state.get("findings") or {}
    initial: list[dict[str, Any]] = []
    if isinstance(records, Mapping):
        for record in records.values():
            history = record.get("history") if isinstance(record, Mapping) else getattr(record, "history", [])
            current = record.get("current") if isinstance(record, Mapping) else getattr(record, "current", None)
            if history:
                first = history[0]
                finding = first.get("finding") if isinstance(first, Mapping) else getattr(first, "finding", None)
                if finding is not None:
                    initial.append(_dump(finding))
                    continue
            if current is not None:
                initial.append(_dump(current))
    return initial or findings_from_state(state)


def capture_review_outputs(
    *,
    start_state: Mapping[str, Any] | None,
    final_state: Mapping[str, Any] | None,
    awaiting_human: bool,
) -> dict[str, Any]:
    """Preserve initial and pre-human classifications independently of the final report."""
    pre_human_state = start_state if awaiting_human else None
    initial = initial_findings_from_history(start_state or final_state)
    pre_human = findings_from_state(pre_human_state) if pre_human_state is not None else initial
    final = findings_from_state(final_state)
    start_items = _dump((start_state or {}).get("human_review_items") or {})
    final_items = _dump((final_state or {}).get("human_review_items") or {})
    decisions = _dump((final_state or {}).get("human_decisions") or {})
    unresolved = []
    if isinstance(decisions, Mapping):
        for review_id, decision in decisions.items():
            decision_type = decision.get("decision_type") if isinstance(decision, Mapping) else None
            if decision_type == "LEAVE_UNRESOLVED":
                unresolved.append(review_id)
    elif isinstance(decisions, list):
        for decision in decisions:
            if isinstance(decision, Mapping) and decision.get("decision_type") == "LEAVE_UNRESOLVED":
                unresolved.append(decision.get("review_id"))
    report = (final_state or {}).get("final_report")
    return {
        "initial_reviewer_findings": initial,
        "pre_human_findings": pre_human,
        "final_findings": final,
        "human_review_items_at_interrupt": start_items,
        "human_review_items_final": final_items,
        "human_decisions": decisions,
        "deliberately_unresolved_review_ids": unresolved,
        "final_report": _dump(report) if report is not None else None,
        "run_status": _dump((final_state or start_state or {}).get("run_status")),
        "awaiting_human": awaiting_human and report is None,
        "notes": [
            "Initial reviewer findings are preserved so later human interpretation changes are not scored as initial detection errors.",
            "Pre-human classifications are taken from the interrupt snapshot when the run paused.",
            "Production ContractReport does not currently expose a dedicated pre-human snapshot field.",
        ],
    }
