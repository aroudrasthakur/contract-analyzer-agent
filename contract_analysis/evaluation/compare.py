"""Compare a structured analysis report with externally supplied expected findings.

This module does not invent expected answers.
Callers supply the expected findings. Human waiting time is reported separately
from active latency.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.core.models import ContractReport, Finding


class EvaluationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_finding_count: int
    matched_finding_count: int
    finding_recall: float | None = None
    finding_precision: float | None = None
    status_match_rate: float | None = None
    citation_support_rate: float | None = None
    unresolved_expected_count: int = 0
    human_escalation_count: int = 0
    human_waiting_seconds: float | None = None
    active_latency_seconds: float | None = None
    llm_calls: int | None = None
    tool_calls: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    run_completed: bool = False
    incomplete_or_failed: bool = False
    notes: list[str] = Field(default_factory=list)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError("expected a mapping or Pydantic model")


def _report_findings(report: ContractReport | Mapping[str, Any]) -> list[Finding | Mapping[str, Any]]:
    if isinstance(report, ContractReport):
        buckets = [
            report.financial_findings,
            report.obligations_findings,
            report.legal_risk_findings,
            report.lifecycle_findings,
            report.completeness_findings,
            report.verified_findings,
            report.unresolved_findings,
        ]
        seen: dict[str, Finding] = {}
        for bucket in buckets:
            for finding in bucket:
                seen[finding.finding_id] = finding
        return list(seen.values())
    data = _as_mapping(report)
    collected: list[Mapping[str, Any]] = []
    for key in (
        "financial_findings",
        "obligations_findings",
        "legal_risk_findings",
        "lifecycle_findings",
        "completeness_findings",
        "verified_findings",
        "unresolved_findings",
        "findings",
    ):
        value = data.get(key) or []
        if isinstance(value, Mapping):
            collected.extend(value.values())
        else:
            collected.extend(value)
    return collected


def _finding_key(finding: Finding | Mapping[str, Any]) -> tuple[str, str]:
    data = finding if isinstance(finding, Mapping) else finding.model_dump(mode="json")
    return (str(data.get("rule_id") or ""), str(data.get("title") or data.get("finding_id") or ""))


def _status(finding: Finding | Mapping[str, Any]) -> str:
    data = finding if isinstance(finding, Mapping) else finding.model_dump(mode="json")
    status = data.get("status")
    return str(getattr(status, "value", status) or "")


def _quotes(finding: Finding | Mapping[str, Any]) -> set[str]:
    data = finding if isinstance(finding, Mapping) else finding.model_dump(mode="json")
    quotes: set[str] = set()
    for key in ("evidence", "related_evidence", "conflicting_evidence"):
        for item in data.get(key) or []:
            quote = item.get("exact_quote") if isinstance(item, Mapping) else getattr(item, "exact_quote", "")
            if quote:
                quotes.add(str(quote))
    return quotes


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def evaluate_report(
    report: ContractReport | Mapping[str, Any],
    expected_findings: Sequence[Mapping[str, Any]],
    *,
    metrics: Mapping[str, Any] | None = None,
    human_waiting_seconds: float | None = None,
) -> EvaluationResult:
    """Score a report against caller-supplied expected findings.

    ``expected_findings`` must be provided by the evaluator. This function does
    not create benchmark documents or default expected answers.
    """
    actual = _report_findings(report)
    expected = list(expected_findings)
    actual_by_key = {_finding_key(item): item for item in actual}
    expected_by_key = {_finding_key(item): item for item in expected}

    matched = 0
    status_matches = 0
    citation_hits = 0
    citation_total = 0
    unresolved_expected = 0
    for key, expected_item in expected_by_key.items():
        actual_item = actual_by_key.get(key)
        if actual_item is None:
            rule_id = key[0]
            actual_item = next(
                (item for item in actual if _finding_key(item)[0] == rule_id),
                None,
            )
        if actual_item is None:
            continue
        matched += 1
        if _status(actual_item) == str(expected_item.get("status") or _status(actual_item)):
            status_matches += 1
        expected_quotes = set(expected_item.get("quotes") or expected_item.get("evidence_quotes") or [])
        if expected_quotes:
            citation_total += 1
            if expected_quotes <= _quotes(actual_item) or expected_quotes & _quotes(actual_item):
                citation_hits += 1
        if str(expected_item.get("status") or "") in {"AMBIGUOUS", "UNVERIFIED"}:
            unresolved_expected += 1

    report_data = report if isinstance(report, Mapping) else report.model_dump(mode="json")
    status = str(
        getattr(report, "overall_analysis_status", None)
        or report_data.get("overall_analysis_status")
        or ""
    )
    status_value = getattr(status, "value", status)
    metrics = dict(metrics or {})
    execution = metrics.get("execution_metrics") if isinstance(metrics.get("execution_metrics"), Mapping) else metrics
    human_wait = human_waiting_seconds
    if human_wait is None:
        human_wait = metrics.get("human_waiting_seconds")
    active = metrics.get("active_execution_seconds")
    if active is None and isinstance(execution, Mapping):
        active = execution.get("active_seconds") or execution.get("active_processing_seconds")
    notes = [
        "Scores compare a structured report with caller-supplied expected findings.",
        "Human waiting time is excluded from active latency.",
        "These measurements compare a report with caller-supplied expected findings.",
        "Issue-level original and expanded policy scoring lives in contract_analysis.evaluation.scoring.score_run.",
    ]
    return EvaluationResult(
        expected_finding_count=len(expected),
        matched_finding_count=matched,
        finding_recall=_rate(matched, len(expected)),
        finding_precision=_rate(matched, len(actual)),
        status_match_rate=_rate(status_matches, matched),
        citation_support_rate=_rate(citation_hits, citation_total),
        unresolved_expected_count=unresolved_expected,
        human_escalation_count=int(metrics.get("human_escalation_count") or 0),
        human_waiting_seconds=None if human_wait is None else float(human_wait),
        active_latency_seconds=None if active is None else float(active),
        llm_calls=_optional_int(execution, "llm_calls", "llm_requests", "model_calls"),
        tool_calls=_optional_int(execution, "tool_calls"),
        total_tokens=_optional_int(execution, "total_tokens"),
        estimated_cost_usd=_optional_float(execution, "estimated_cost_usd"),
        run_completed=str(status_value) in {"COMPLETE", "COMPLETE_WITH_UNRESOLVED_ISSUES"},
        incomplete_or_failed=str(status_value) in {"PARTIAL", "FAILED"},
        notes=notes,
    )


def _optional_int(payload: Mapping[str, Any] | None, *keys: str) -> int | None:
    if not isinstance(payload, Mapping):
        return None
    for key in keys:
        if payload.get(key) is not None:
            return int(payload[key])
    return None


def _optional_float(payload: Mapping[str, Any] | None, *keys: str) -> float | None:
    if not isinstance(payload, Mapping):
        return None
    for key in keys:
        if payload.get(key) is not None:
            return float(payload[key])
    return None
