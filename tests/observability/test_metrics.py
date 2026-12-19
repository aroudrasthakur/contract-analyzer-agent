"""Deterministic metric definitions."""

from __future__ import annotations

from contract_analysis.core.models import ExecutionMetrics
from contract_analysis.observability.metrics import (
    METRIC_KEYS,
    compute_deterministic_metrics,
    feedback_items,
    flatten_metric_values,
    rate,
)
from contract_analysis.observability.snapshot import ExecutionMetricsSnapshot, persist_snapshot
from contract_analysis.observability.stats import TraceStats


def test_rate_is_null_when_denominator_is_zero_or_missing() -> None:
    assert rate(0, 0) == {"value": None, "numerator": 0, "denominator": 0}
    assert rate(None, None)["value"] is None
    assert rate(1, 4)["value"] == 0.25


def test_empty_state_metrics_are_null_not_zero() -> None:
    metrics = compute_deterministic_metrics({}, stats=TraceStats())
    for key in METRIC_KEYS:
        assert key in metrics
    assert metrics["rule_coverage_rate"]["value"] is None
    assert metrics["citation_validity_rate"]["value"] is None
    assert metrics["semantic_verification_rate"]["value"] is None
    assert metrics["estimated_cost_usd"] is None
    items = feedback_items(metrics)
    assert all(item["score"] is not None or item["value"] is not None for item in items)
    assert "rule_coverage_rate" not in {item["key"] for item in items}


def test_feedback_omits_oversized_numeric_scores() -> None:
    snapshot = ExecutionMetricsSnapshot(
        input_tokens=150_000,
        output_tokens=50_668,
        total_tokens=200_668,
    )
    metrics = compute_deterministic_metrics(
        {"observability_context": persist_snapshot({}, snapshot)}
    )
    items = {item["key"]: item for item in feedback_items(metrics)}
    token_item = items["total_tokens"]
    assert token_item["score"] is None
    assert token_item["value"] == {"count": 200_668}


def test_execution_metrics_derived_values() -> None:
    snapshot = ExecutionMetricsSnapshot(
        input_tokens=100,
        output_tokens=40,
        total_tokens=140,
        reassessment_calls=2,
    )
    metrics = compute_deterministic_metrics(
        {
            "observability_context": persist_snapshot({}, snapshot),
            "execution_metrics": ExecutionMetrics(input_tokens=100, output_tokens=40),
        }
    )
    assert metrics["total_tokens"] == 140
    assert metrics["reassessment_round_count"] == 2
    assert metrics["guardrail_termination_status"] == "none"
    flat = flatten_metric_values(metrics)
    assert flat["metric.total_tokens"] == 140
    assert flat["metric.rule_coverage_rate"] is None


def test_review_metrics_read_checkpoint_snapshot() -> None:
    from contract_analysis.observability.metrics import compute_review_metrics

    snapshot = ExecutionMetricsSnapshot(
        llm_requests=2,
        input_tokens=20,
        output_tokens=8,
        total_tokens=28,
        review_agent_iterations=2,
        recursion_limit=50,
    )
    metrics = compute_review_metrics(
        {
            "analysis_id": "rev",
            "architecture_version": "2",
            "observability_context": persist_snapshot({}, snapshot),
            "recursion_limit": 50,
        }
    )
    assert metrics["metric_schema_version"] == "2"
    assert metrics["llm_requests"] == 2
    assert metrics["total_tokens"] == 28
    assert metrics["review_agent_iterations"] == 2


def test_unknown_model_makes_cost_unknown() -> None:
    stats = TraceStats()
    stats.record_llm(
        retry=False,
        failed=False,
        structured_failure=False,
        input_tokens=10,
        output_tokens=5,
        cost_usd=None,
        concurrent=1,
    )
    assert stats.estimated_cost() is None
