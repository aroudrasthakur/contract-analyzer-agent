"""Lightweight comparison of structured reports against externally supplied expected findings."""

from contract_analysis.evaluation.compare import EvaluationResult, evaluate_report
from contract_analysis.evaluation.runner import (
    agreement_across_runs,
    baseline_metric_catalog,
    jaccard,
    run_evaluation,
    write_pre_refactor_baseline_snapshot,
)

__all__ = [
    "EvaluationResult",
    "agreement_across_runs",
    "baseline_metric_catalog",
    "evaluate_report",
    "jaccard",
    "run_evaluation",
    "write_pre_refactor_baseline_snapshot",
]
