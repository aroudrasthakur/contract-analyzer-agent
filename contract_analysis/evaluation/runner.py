"""Optional evaluation runner for user-supplied contracts.

Billable analyses run only when this module is invoked explicitly.
The runner does not create sample contracts or invent expected findings.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from uuid import uuid4

from contract_analysis.core.config import Settings
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import ContractReport
from contract_analysis.core.state import new_analysis_id
from contract_analysis.evaluation.compare import evaluate_report
from contract_analysis.graph.execution import get_analysis_metrics, start_review
from contract_analysis.rules import load_company_policies_as_core

UNAVAILABLE_BASELINE_METRICS: dict[str, str] = {
    "criterion_evaluation_coverage_rate": (
        "unavailable: the current architecture tracks rule-level coverage only"
    ),
    "criterion_outcome_agreement": (
        "unavailable: criterion-level assessments are not required by the current architecture"
    ),
    "materiality_agreement": (
        "unavailable: materiality is not a first-class field on current findings"
    ),
    "open_ended_finding_agreement": (
        "unavailable: open-ended review is not an explicit current responsibility"
    ),
}

AVAILABLE_BASELINE_METRICS: tuple[str, ...] = (
    "llm_calls",
    "input_tokens",
    "output_tokens",
    "end_to_end_latency_seconds",
    "finding_count",
    "human_review_request_count",
    "evidence_verification_rate",
    "rule_coverage_rate",
    "independent_run_agreement",
    "cli_web_agreement",
)


def jaccard(left: set[str], right: set[str]) -> float:
    """Jaccard similarity. Two empty sets are defined as 1."""
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def _finding_keys(report: ContractReport | Mapping[str, Any] | None) -> set[str]:
    if report is None:
        return set()
    data = report.model_dump(mode="json") if isinstance(report, ContractReport) else dict(report)
    keys: set[str] = set()
    for bucket in (
        "financial_findings",
        "obligations_findings",
        "legal_risk_findings",
        "lifecycle_findings",
        "completeness_findings",
        "verified_findings",
        "unresolved_findings",
        "open_ended_findings",
        "findings",
    ):
        items = data.get(bucket) or []
        if isinstance(items, Mapping):
            items = list(items.values())
        for item in items:
            payload = item if isinstance(item, Mapping) else getattr(item, "model_dump", lambda **_: {})(mode="json")
            rule_id = str(payload.get("rule_id") or "")
            status = str(payload.get("status") or "")
            quotes = []
            for evidence in payload.get("evidence") or []:
                quote = evidence.get("exact_quote") if isinstance(evidence, Mapping) else getattr(evidence, "exact_quote", "")
                if quote:
                    quotes.append(str(quote)[:80])
            keys.add("|".join([rule_id, status, quotes[0] if quotes else str(payload.get("finding_id") or "")]))
    return keys


def _rule_outcomes(state: Mapping[str, Any]) -> set[str]:
    outcomes = state.get("rule_outcomes") or {}
    keys: set[str] = set()
    for rule_id, outcome in outcomes.items():
        classification = getattr(outcome, "classification", None)
        value = getattr(classification, "value", classification)
        keys.add(f"{rule_id}:{value}")
    return keys


def collect_run_metrics(state: Mapping[str, Any], metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Extract comparable metrics from one completed or paused analysis."""
    report = state.get("final_report")
    findings = state.get("findings") or {}
    human_items = state.get("human_review_items") or {}
    coverage = metrics.get("rule_coverage") if isinstance(metrics.get("rule_coverage"), Mapping) else {}
    citations = metrics.get("citation_validation") if isinstance(metrics.get("citation_validation"), Mapping) else {}
    execution = metrics.get("execution_metrics") if isinstance(metrics.get("execution_metrics"), Mapping) else {}
    criterion_rate = metrics.get("criterion_evaluation_coverage_rate")
    criterion_available = False
    if isinstance(criterion_rate, Mapping):
        criterion_available = criterion_rate.get("value") is not None
    elif criterion_rate is not None:
        criterion_available = True
    return {
        "analysis_id": state.get("analysis_id"),
        "run_status": getattr(state.get("run_status"), "value", state.get("run_status")),
        "overall_analysis_status": (
            report.overall_analysis_status.value
            if isinstance(report, ContractReport)
            else None
        ),
        "llm_calls": metrics.get("llm_requests", execution.get("llm_calls")),
        "input_tokens": metrics.get("input_tokens", execution.get("input_tokens")),
        "output_tokens": metrics.get("output_tokens", execution.get("output_tokens")),
        "end_to_end_latency_seconds": metrics.get("active_execution_seconds"),
        "finding_count": len(findings),
        "human_review_request_count": len(human_items),
        "evidence_verification_rate": citations.get("citation_validity_rate")
        or metrics.get("citation_validity_rate"),
        "rule_coverage_rate": coverage.get("rule_coverage_rate") or metrics.get("rule_coverage_rate"),
        "criterion_evaluation_coverage_rate": criterion_rate if criterion_available else None,
        "criterion_evaluation_coverage_available": criterion_available,
        "finding_keys": sorted(_finding_keys(report if isinstance(report, ContractReport) else None)),
        "rule_outcome_keys": sorted(_rule_outcomes(state)),
        "human_escalation_keys": sorted(str(key) for key in human_items),
    }


def agreement_across_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare independent runs. Agreement is not analytical accuracy."""
    if len(runs) < 2:
        return {
            "run_count": len(runs),
            "finding_jaccard": None,
            "rule_outcome_jaccard": None,
            "human_escalation_jaccard": None,
            "notes": ["Independent-run agreement requires at least two runs."],
        }
    finding_scores: list[float] = []
    outcome_scores: list[float] = []
    human_scores: list[float] = []
    for index, left in enumerate(runs):
        for right in runs[index + 1 :]:
            finding_scores.append(jaccard(set(left.get("finding_keys") or []), set(right.get("finding_keys") or [])))
            outcome_scores.append(
                jaccard(set(left.get("rule_outcome_keys") or []), set(right.get("rule_outcome_keys") or []))
            )
            human_scores.append(
                jaccard(
                    set(left.get("human_escalation_keys") or []),
                    set(right.get("human_escalation_keys") or []),
                )
            )
    return {
        "run_count": len(runs),
        "finding_jaccard": sum(finding_scores) / len(finding_scores),
        "rule_outcome_jaccard": sum(outcome_scores) / len(outcome_scores),
        "human_escalation_jaccard": sum(human_scores) / len(human_scores),
        "notes": [
            "Repeated model agreement is not analytical accuracy.",
            "Finding comparison uses normalized rule, status, and evidence keys.",
        ],
    }


def baseline_metric_catalog(*, architecture: str) -> dict[str, Any]:
    """Describe which metrics the evaluated architecture can expose."""
    unavailable = dict(UNAVAILABLE_BASELINE_METRICS)
    available = list(AVAILABLE_BASELINE_METRICS)
    if architecture != "baseline":
        unavailable = {
            key: value
            for key, value in unavailable.items()
            if key == "cli_web_agreement"
        }
        available.extend(
            [
                "criterion_evaluation_coverage_rate",
                "criterion_outcome_agreement",
                "materiality_agreement",
                "open_ended_finding_agreement",
            ]
        )
    return {
        "architecture": architecture,
        "available_metrics": available,
        "unavailable_metrics": unavailable,
        "accuracy_metrics_require_expected_findings": True,
        "billable_runs_are_user_initiated": True,
    }


async def run_evaluation(
    pdf_path: str | Path,
    *,
    settings: Settings,
    company_policy: str | Path | None = None,
    runs: int = 1,
    expected_path: str | Path | None = None,
    architecture: str = "revised",
    output_path: str | Path | None = None,
    review_model: Any | None = None,
) -> dict[str, Any]:
    """Run one or more non-interactive analyses and write a metrics snapshot."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"Contract file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Unsupported input: expected a PDF file, got {path.name}")
    if runs < 1:
        raise ValueError("runs must be >= 1")

    policies = None
    if company_policy:
        policies = load_company_policies_as_core(company_policy)

    expected_findings: list[dict[str, Any]] = []
    if expected_path:
        raw = json.loads(Path(expected_path).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            expected_findings = [dict(item) for item in raw]
        elif isinstance(raw, Mapping):
            expected_findings = [dict(item) for item in (raw.get("findings") or raw.get("expected_findings") or [])]
        else:
            raise ValueError("expected findings file must contain a list or an object with findings")

    run_payloads: list[dict[str, Any]] = []
    correctness: list[dict[str, Any]] = []
    for index in range(runs):
        analysis_id = new_analysis_id(stable_id("eval", path.name, uuid4().hex, str(index)))
        state = await start_review(
            pdf_path=path,
            settings=settings,
            analysis_id=analysis_id,
            company_policies=policies,
            company_policy_path=company_policy,
            interactive=False,
            review_model=review_model,
            force_fresh=architecture != "baseline",
        )
        metrics = await get_analysis_metrics(analysis_id, settings=settings)
        payload = collect_run_metrics(state, metrics)
        run_payloads.append(payload)
        report = state.get("final_report")
        if expected_findings and isinstance(report, ContractReport):
            scored = evaluate_report(report, expected_findings, metrics=metrics)
            correctness.append(scored.model_dump(mode="json"))

    catalog = baseline_metric_catalog(architecture=architecture)
    result = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "architecture": architecture,
        "pdf_name": path.name,
        "company_policy": Path(company_policy).name if company_policy else None,
        "model": settings.contract_analysis_model,
        "runs": run_payloads,
        "agreement": agreement_across_runs(run_payloads),
        "correctness": correctness or None,
        "correctness_available": bool(expected_findings),
        "metric_catalog": catalog,
        "notes": [
            "Do not equate repeated model agreement with analytical accuracy.",
            "Criterion-level coverage is recorded as unavailable when the architecture does not expose it.",
            "This command performs billable model calls only because it was invoked explicitly.",
        ],
    }
    destination = Path(output_path) if output_path else (
        Path(".runtime") / "evaluation" / f"{architecture}_{path.stem}_{uuid4().hex[:8]}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    result["output_path"] = str(destination)
    return result


def write_pre_refactor_baseline_snapshot(
    *,
    backend_tests: str,
    frontend_tests: str,
    output_path: str | Path | None = None,
) -> Path:
    """Record non-billable baseline facts before production analysis changes."""
    destination = Path(output_path) if output_path else Path(".runtime") / "evaluation" / "baseline_pre_refactor.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "architecture": "baseline",
        "backend_tests": backend_tests,
        "frontend_tests": frontend_tests,
        "live_analysis_metrics": None,
        "live_analysis_metrics_note": (
            "Billable baseline analyses were not executed automatically. "
            "Run python -m contract_analysis evaluate-baseline PATH.pdf to capture them."
        ),
        "metric_catalog": baseline_metric_catalog(architecture="baseline"),
    }
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return destination
