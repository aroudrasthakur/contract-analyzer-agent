"""Aggregate operational metrics, runtime percentiles, and repeatability."""

from __future__ import annotations

from statistics import median
from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.evaluation.matching import collect_findings, finding_view, normalize_quote


class RuntimeSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_count: int
    median_seconds: float | None = None
    p95_seconds: float | None = None
    sufficient_for_p95: bool = False
    notes: list[str] = Field(default_factory=list)


class RepeatabilitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str
    repeat_count: int
    identical_issue_sets: bool = False
    pairwise_agreement: float | None = None
    notes: list[str] = Field(default_factory=list)


def percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(item) for item in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def summarize_runtime(active_seconds: Sequence[float], *, min_p95_samples: int = 5) -> RuntimeSummary:
    samples = [float(item) for item in active_seconds]
    notes = []
    sufficient = len(samples) >= min_p95_samples
    if not sufficient:
        notes.append(
            f"p95 is omitted until at least {min_p95_samples} runtime samples are available."
        )
    return RuntimeSummary(
        sample_count=len(samples),
        median_seconds=None if not samples else float(median(samples)),
        p95_seconds=percentile(samples, 95) if sufficient else None,
        sufficient_for_p95=sufficient,
        notes=notes,
    )


def issue_signature(findings: Sequence[Any]) -> frozenset[tuple[str, tuple[str, ...]]]:
    signature: set[tuple[str, tuple[str, ...]]] = set()
    for item in collect_findings(list(findings)):
        quotes = tuple(sorted({normalize_quote(quote) for quote in item.quotes if quote}))
        signature.add((item.status, quotes))
    return frozenset(signature)


def measure_repeatability(document: str, runs: Sequence[Sequence[Any]]) -> RepeatabilitySummary:
    signatures = [issue_signature(findings) for findings in runs]
    if len(signatures) < 2:
        return RepeatabilitySummary(
            document=document,
            repeat_count=len(signatures),
            notes=["Repeatability requires at least two independent runs of the same document."],
        )
    agreements = 0
    pairs = 0
    for index, left in enumerate(signatures):
        for right in signatures[index + 1 :]:
            pairs += 1
            union = left | right
            if not union:
                agreements += 1
            else:
                agreements += len(left & right) / len(union)
    identical = all(item == signatures[0] for item in signatures)
    return RepeatabilitySummary(
        document=document,
        repeat_count=len(signatures),
        identical_issue_sets=identical,
        pairwise_agreement=None if pairs == 0 else agreements / pairs,
    )


def _optional_number(payload: Mapping[str, Any] | None, *keys: str) -> float | int | None:
    if not isinstance(payload, Mapping):
        return None
    for key in keys:
        if payload.get(key) is not None:
            return payload[key]
    return None


def extract_operational_metrics(
    report: Mapping[str, Any] | Any,
    *,
    state: Mapping[str, Any] | None = None,
    public_metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    report_data = report if isinstance(report, Mapping) else report.model_dump(mode="json")
    execution = report_data.get("execution_metrics") or {}
    metrics = dict(public_metrics or {})
    snapshot = metrics.get("execution_metrics") if isinstance(metrics.get("execution_metrics"), Mapping) else {}
    findings = collect_findings(report_data)
    verification_ids: list[str] = []
    state = state or {}
    raw_verifications = state.get("verification_results") or {}
    if isinstance(raw_verifications, Mapping):
        verification_ids = [str(key) for key in raw_verifications]
    elif isinstance(raw_verifications, list):
        verification_ids = [str(item.get("finding_id") or "") for item in raw_verifications if isinstance(item, Mapping)]
    duplicate_verifications = len(verification_ids) - len(set(verification_ids))
    review_items = state.get("human_review_items") or {}
    review_ids = list(review_items) if isinstance(review_items, Mapping) else [
        str(item.get("review_id") or "") for item in review_items
    ]
    repeated_review_items = len(review_ids) - len(set(review_ids))
    association_errors = _state_association_errors(state, findings)
    coverage = report_data.get("rule_coverage") or []
    evaluated = sum(1 for item in coverage if (item.get("evaluated") if isinstance(item, Mapping) else getattr(item, "evaluated", False)))
    coverage_total = len(coverage)
    validation_issues = state.get("validation_issues") or {}
    validation_failures = len(validation_issues) if isinstance(validation_issues, (Mapping, list)) else 0
    missing_telemetry = []
    cached = _optional_number(metrics, "cached_input_tokens")
    reasoning = _optional_number(metrics, "reasoning_tokens")
    if cached is None:
        missing_telemetry.append("cached_input_tokens")
    if reasoning is None:
        missing_telemetry.append("reasoning_tokens")
    if not coverage:
        missing_telemetry.append("rule_coverage")
    return {
        "llm_calls": _optional_number(metrics, "llm_requests", "llm_calls")
        or _optional_number(execution, "llm_calls")
        or _optional_number(snapshot, "llm_calls"),
        "tool_calls": _optional_number(metrics, "tool_calls")
        or _optional_number(execution, "tool_calls")
        or _optional_number(snapshot, "tool_calls"),
        "validation_passes": _optional_number(metrics, "validation_passes")
        or _optional_number(execution, "validation_passes"),
        "validation_failures": validation_failures,
        "correction_iterations": _optional_number(metrics, "correction_calls", "retry_count"),
        "input_tokens": _optional_number(metrics, "input_tokens") or _optional_number(execution, "input_tokens"),
        "output_tokens": _optional_number(metrics, "output_tokens") or _optional_number(execution, "output_tokens"),
        "cached_input_tokens": cached,
        "reasoning_tokens": reasoning,
        "estimated_cost_usd": _optional_number(metrics, "estimated_cost_usd")
        or _optional_number(execution, "estimated_cost_usd"),
        "active_seconds": _optional_number(metrics, "active_execution_seconds")
        or _optional_number(execution, "active_seconds"),
        "human_waiting_seconds": _optional_number(metrics, "human_waiting_seconds"),
        "rule_coverage": None if coverage_total == 0 else evaluated / coverage_total,
        "duplicate_verification_count": duplicate_verifications,
        "repeated_review_items": repeated_review_items,
        "state_association_errors": association_errors,
        "missing_production_telemetry": missing_telemetry,
    }


def _state_association_errors(state: Mapping[str, Any], findings: Sequence[Any]) -> list[str]:
    errors: list[str] = []
    finding_ids = {
        item.finding_id if hasattr(item, "finding_id") else finding_view(item).finding_id
        for item in findings
    }
    state_findings = state.get("findings") or {}
    if isinstance(state_findings, Mapping):
        finding_ids.update(str(key) for key in state_findings)
    decisions = state.get("human_decisions") or {}
    items = state.get("human_review_items") or {}
    if isinstance(decisions, Mapping) and isinstance(items, Mapping):
        for review_id, decision in decisions.items():
            if review_id not in items:
                errors.append(f"human decision {review_id} has no matching review item")
                continue
            item = items[review_id]
            related = item.get("related_finding_ids") if isinstance(item, Mapping) else getattr(item, "related_finding_ids", [])
            for finding_id in related or []:
                if finding_ids and finding_id not in finding_ids:
                    errors.append(
                        f"review item {review_id} references missing finding {finding_id}"
                    )
            decision_id = decision.get("review_id") if isinstance(decision, Mapping) else getattr(decision, "review_id", review_id)
            if str(decision_id) != str(review_id):
                errors.append(f"human decision key {review_id} does not match review_id {decision_id}")
    outcomes = state.get("rule_outcomes") or {}
    if isinstance(outcomes, Mapping):
        for rule_id, outcome in outcomes.items():
            linked = outcome.get("finding_ids") if isinstance(outcome, Mapping) else getattr(outcome, "finding_ids", [])
            for finding_id in linked or []:
                if finding_ids and finding_id not in finding_ids:
                    errors.append(f"rule {rule_id} links missing finding {finding_id}")
    return errors
