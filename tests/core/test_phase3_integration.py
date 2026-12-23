"""Phase 3 wiring tests for canonical updates and identity merges."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from contract_analysis.core.identity import IdentityError
from contract_analysis.core.models import (
    DecisionType,
    FindingStatus,
    HumanDecision,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.reducers import merge_findings, merge_human_decisions, merge_verification_results
from contract_analysis.core.state import initial_review_state
from contract_analysis.core.state_updates import apply_canonical_review_update
from tests.core.conftest import make_finding


def test_canonical_verification_snapshot_survives_graph_reducer(sample_document) -> None:
    finding = make_finding("f_verify", status=FindingStatus.RISK_IDENTIFIED, with_evidence=True)
    state = initial_review_state(sample_document, analysis_id="analysis-phase3-verify")
    state["findings"] = merge_findings({}, finding)
    stored = VerificationResult(
        finding_id="f_verify",
        verdict=Verdict.SUPPORTED,
        explanation="The quote supports the claimed risk.",
    )
    state["verification_results"] = merge_verification_results({}, stored)
    revised = finding.model_copy(
        update={"observation": "The payment clause now asserts a different obligation."}
    )
    canonical = apply_canonical_review_update(state, findings=[revised])
    persisted = merge_verification_results(
        state["verification_results"],
        canonical["verification_results"],
    )
    findings = merge_findings(state["findings"], canonical["findings"])
    assert "f_verify" not in persisted
    assert findings["f_verify"].current.verification_status is None
    assert findings["f_verify"].current.observation == revised.observation


def test_list_verification_updates_still_upsert() -> None:
    first = VerificationResult(
        finding_id="keep",
        verdict=Verdict.SUPPORTED,
        explanation="first",
    )
    second = VerificationResult(
        finding_id="other",
        verdict=Verdict.SUPPORTED,
        explanation="second",
    )
    merged = merge_verification_results(None, [first])
    merged = merge_verification_results(merged, [second])
    assert set(merged) == {"keep", "other"}


def test_conflicting_human_decision_merge_raises_identity_error() -> None:
    first = HumanDecision(
        review_id="review_conflict",
        decision_type=DecisionType.LEAVE_UNRESOLVED,
        justification="Still unknown.",
        reviewer="reviewer-1",
        timestamp=datetime.now(timezone.utc),
    )
    conflict = first.model_copy(update={"justification": "A different unresolved reason."})
    merged = merge_human_decisions(None, first)
    with pytest.raises(IdentityError, match="conflicting human decision"):
        merge_human_decisions(merged, conflict)
