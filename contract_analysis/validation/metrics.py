"""Internal coverage metrics (deterministic, not checkpointed)."""

from __future__ import annotations

from dataclasses import dataclass

from contract_analysis.core.models import RuleCoverageEntry


@dataclass(frozen=True)
class CoverageMetrics:
    total_general_rules: int
    applicable_rules: int
    not_applicable_rules: int
    evaluated_rules: int
    successfully_verified_rules: int
    missing_evaluations: int
    unresolved_rules: int
    pct_applicable_evaluated: float
    pct_applicable_verified: float
    substantive_chunks: int
    substantive_chunks_reviewed: int
    pct_substantive_chunks_reviewed: float
    rule_entries: tuple[RuleCoverageEntry, ...]


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 100.0 if numerator == 0 else 0.0
    return round(100.0 * numerator / denominator, 2)