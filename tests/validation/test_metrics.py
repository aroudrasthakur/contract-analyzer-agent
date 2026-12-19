from __future__ import annotations

from contract_analysis.reporting.summary import build_executive_summary
from contract_analysis.validation.coverage import compute_coverage_metrics
from contract_analysis.validation.metrics import _pct
from tests.validation.conftest import review_state


def test_pct_zero_denominator_is_zero_not_one_hundred() -> None:
    assert _pct(0, 0) == 0.0


def test_review_coverage_counts_mandatory_and_missing_outcomes() -> None:
    from contract_analysis.core.models import RuleAssignment, SpecialistRole
    from contract_analysis.validation.metrics import review_coverage_metrics

    from contract_analysis.core.models import ReviewRule

    state = review_state(findings={})
    state["review_rules"] = [
        ReviewRule(
            rule_id="GEN-01",
            category="General",
            name="Parties",
            assigned_agent=SpecialistRole.COMPLETENESS,
            criteria=["Identify parties"],
            applicability_guidance="Always",
            requires_evidence=True,
        ),
        ReviewRule(
            rule_id="FIN-01",
            category="Financial",
            name="Fees",
            assigned_agent=SpecialistRole.FINANCIAL,
            criteria=["Identify fees"],
            applicability_guidance="If fees exist",
            requires_evidence=True,
        ),
    ]
    state["rule_applicability"] = {
        "GEN-01": RuleAssignment(
            rule_id="GEN-01",
            applicable=True,
            applicability_reason="Mandatory.",
        ),
        "FIN-01": RuleAssignment(
            rule_id="FIN-01",
            applicable=False,
            applicability_reason="No fees in this contract.",
        ),
    }
    metrics = review_coverage_metrics(state, duration_ms=3.0)
    assert metrics.total_rules == 2
    assert metrics.applicable_rules == 1
    assert metrics.justified_exclusions == 1
    assert metrics.missing_rule_outcomes >= 1
    assert "GEN-01" in metrics.missing_rule_ids


def test_citation_metrics_are_independent_of_semantic_support() -> None:
    from contract_analysis.core.models import CitationMatchStatus, FindingRecord
    from contract_analysis.validation.metrics import citation_validation_metrics, semantic_review_counts
    from tests.core.conftest import make_finding

    finding = make_finding("finding_cite")
    if finding.evidence:
        finding = finding.model_copy(
            update={
                "evidence": [
                    finding.evidence[0].model_copy(update={"citation_match": CitationMatchStatus.EXACT})
                ]
            }
        )
    state = review_state(
        findings={
            finding.finding_id: FindingRecord(
                finding_id=finding.finding_id,
                current_revision=1,
                current=finding,
                history=[],
            )
        }
    )
    citations = citation_validation_metrics(state, duration_ms=1.0)
    assert citations.measures == "citation_integrity_not_semantic_support"
    assert citations.citations_checked >= 0
    counts = semantic_review_counts(state)
    assert set(counts) >= {"supported", "unsupported", "ambiguous", "partially_supported"}


def test_executive_summary_without_rule_assignments() -> None:
    state = review_state(findings={})
    state["rule_applicability"] = {}
    summary = build_executive_summary(
        state,
        metrics=compute_coverage_metrics(state),
        verified=[],
        unresolved=[],
    )
    assert "100.0% of applicable rules evaluated" not in summary
    assert "missing evaluations=" in summary