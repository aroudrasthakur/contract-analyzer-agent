"""Evaluation helpers: lightweight report comparison and the reproducible harness."""

from contract_analysis.evaluation.compare import EvaluationResult, evaluate_report
from contract_analysis.evaluation.scoring import ScoreCard, score_run

__all__ = ["EvaluationResult", "ScoreCard", "evaluate_report", "score_run"]
