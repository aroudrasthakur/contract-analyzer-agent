from __future__ import annotations

from contract_analysis.reporting.summary import build_executive_summary
from contract_analysis.validation.coverage import compute_coverage_metrics
from contract_analysis.validation.metrics import _pct
from tests.validation.conftest import base_state


def test_pct_zero_denominator_is_zero_not_one_hundred() -> None:
    assert _pct(0, 0) == 0.0


def test_executive_summary_without_rule_assignments() -> None:
    state = base_state(findings={})
    state["rule_assignments"] = {}
    summary = build_executive_summary(
        state,
        metrics=compute_coverage_metrics(state),
        verified=[],
        unresolved=[],
    )
    assert "100.0% of applicable rules evaluated" not in summary
    assert "no rules were evaluated" in summary