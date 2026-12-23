"""Phase 2B regression tests for finding identity and canonical state updates."""

from __future__ import annotations

import pytest

from contract_analysis.agents.review_parse import deduplicate_findings
from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractType,
    FindingStatus,
    HumanResolutionStatus,
    InterpretationStatus,
    RuleOutcome,
    Severity,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.reducers import (
    merge_classification,
    merge_findings,
    merge_rule_outcomes,
    merge_verification_results,
)
from contract_analysis.core.state import build_checkpoint_serializer, initial_review_state
from contract_analysis.core.state_updates import StateUpdateError, apply_canonical_review_update
from tests.core.conftest import make_finding


def test_stable_finding_ids_after_reordering() -> None:
    first = make_finding("f_alpha")
    second = make_finding("f_beta")
    merged = merge_findings({}, [first, second])
    reordered = merge_findings(merged, [second, first])
    assert set(reordered) == {"f_alpha", "f_beta"}
    assert reordered["f_alpha"].current.finding_id == "f_alpha"
    assert reordered["f_beta"].current.finding_id == "f_beta"
    assert reordered["f_alpha"].current_revision == 1
    assert reordered["f_beta"].current_revision == 1


def test_stable_finding_ids_after_title_change() -> None:
    original = make_finding("f_title")
    merged = merge_findings({}, original)
    renamed = original.model_copy(update={"title": "Corrected payment heading"})
    updated = merge_findings(merged, renamed)
    assert list(updated) == ["f_title"]
    assert updated["f_title"].current.finding_id == "f_title"
    assert updated["f_title"].current.title == "Corrected payment heading"
    assert updated["f_title"].current_revision == 2


def test_unknown_and_duplicate_finding_ids_are_rejected(sample_document) -> None:
    finding = make_finding("f_dup")
    state = initial_review_state(sample_document, analysis_id="analysis-ids")
    with pytest.raises(StateUpdateError, match="duplicate finding_id"):
        apply_canonical_review_update(
            state,
            findings=[finding, finding.model_copy(update={"title": "Other"})],
        )
    with pytest.raises(ValueError, match="duplicate finding identifier"):
        deduplicate_findings([finding, finding.model_copy(update={"title": "Other"})])
    distinct = make_finding("f_other").model_copy(
        update={"title": finding.title, "rule_id": finding.rule_id, "rule_ids": [finding.rule_id]}
    )
    kept = deduplicate_findings([finding, distinct])
    assert [item.finding_id for item in kept] == ["f_dup", "f_other"]
    with pytest.raises(StateUpdateError, match="unknown finding"):
        apply_canonical_review_update(
            state,
            verification_results=[
                VerificationResult(
                    finding_id="no-such-finding",
                    verdict=Verdict.SUPPORTED,
                    explanation="Unknown reference.",
                )
            ],
        )


def test_partial_correction_preserves_unrelated_findings() -> None:
    keep = make_finding("keep")
    change = make_finding("change")
    merged = merge_findings({}, [keep, change])
    revised = change.model_copy(update={"observation": "Corrected observation."})
    updated = merge_findings(merged, [revised])
    assert set(updated) == {"keep", "change"}
    assert updated["keep"].current.observation == keep.observation
    assert updated["change"].current.observation == "Corrected observation."


def test_empty_fields_preserve_valid_metadata() -> None:
    classification = ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation='Northbridge Analytics LLC ("Provider") and Helio Retail Inc. ("Customer").',
        evidence=[],
    )
    preserved = merge_classification(
        classification,
        classification.model_copy(update={"explanation": ""}),
    )
    assert preserved is not None
    assert "Northbridge Analytics LLC" in preserved.explanation
    outcomes = merge_rule_outcomes(
        None,
        [RuleOutcome(rule_id="GEN-01", classification=FindingStatus.CLEAR, notes="Named parties.")],
    )
    outcomes = merge_rule_outcomes(
        outcomes,
        [RuleOutcome(rule_id="GEN-01", classification=FindingStatus.CLEAR, notes="")],
    )
    assert outcomes["GEN-01"].notes == "Named parties."


def test_verification_invalidation_after_substantive_revision(sample_document) -> None:
    finding = make_finding("f_verify", status=FindingStatus.RISK_IDENTIFIED, with_evidence=True)
    state = initial_review_state(sample_document, analysis_id="analysis-verify")
    state["findings"] = merge_findings({}, finding)
    state["verification_results"] = merge_verification_results(
        {},
        VerificationResult(
            finding_id="f_verify",
            verdict=Verdict.SUPPORTED,
            explanation="The quote supports the claimed risk.",
        ),
    )
    revised = finding.model_copy(
        update={"observation": "The payment clause now asserts a different obligation."}
    )
    updated = apply_canonical_review_update(state, findings=[revised])
    assert "f_verify" not in updated["verification_results"]
    assert updated["findings"]["f_verify"].current.verification_status is None
    assert state["verification_results"]["f_verify"].verdict == Verdict.SUPPORTED


def test_verification_preserved_for_unchanged_findings(sample_document) -> None:
    finding = make_finding("f_keep", status=FindingStatus.RISK_IDENTIFIED, with_evidence=True)
    other = make_finding("f_other")
    state = initial_review_state(sample_document, analysis_id="analysis-keep-verify")
    state["findings"] = merge_findings({}, [finding, other])
    stored = VerificationResult(
        finding_id="f_keep",
        verdict=Verdict.SUPPORTED,
        explanation="Evidence supports the finding.",
    )
    state["verification_results"] = {"f_keep": stored}
    updated = apply_canonical_review_update(
        state,
        findings=[other.model_copy(update={"title": "Unrelated heading"})],
    )
    assert updated["verification_results"]["f_keep"].verdict == Verdict.SUPPORTED
    assert updated["findings"]["f_keep"].current.observation == finding.observation


def test_failed_update_preserves_valid_state(sample_document) -> None:
    finding = make_finding("f_valid")
    state = initial_review_state(sample_document, analysis_id="analysis-atomic")
    state["findings"] = merge_findings({}, finding)
    snapshot = state["findings"]["f_valid"].current.model_dump(mode="json")
    with pytest.raises(StateUpdateError, match="unknown finding"):
        apply_canonical_review_update(
            state,
            findings=[finding.model_copy(update={"title": "Should not commit"})],
            verification_results=[
                VerificationResult(
                    finding_id="missing-finding",
                    verdict=Verdict.SUPPORTED,
                    explanation="Invalid reference.",
                )
            ],
        )
    assert state["findings"]["f_valid"].current.model_dump(mode="json") == snapshot


def test_party_names_survive_partial_correction() -> None:
    finding = make_finding("f_parties").model_copy(
        update={
            "affected_parties": [
                "Northbridge Analytics LLC",
                "Helio Retail Inc.",
            ]
        }
    )
    merged = merge_findings({}, finding)
    generic = finding.model_copy(
        update={
            "observation": "Corrected observation only.",
            "affected_parties": ["Customer", "Provider"],
        }
    )
    updated = merge_findings(merged, generic)
    assert updated["f_parties"].current.affected_parties == [
        "Northbridge Analytics LLC",
        "Helio Retail Inc.",
    ]
    corrected = finding.model_copy(
        update={"affected_parties": ["Northbridge Analytics LLC", "Helio Retail Incorporated"]}
    )
    justified = merge_findings(updated, corrected)
    assert "Helio Retail Incorporated" in justified["f_parties"].current.affected_parties


def test_human_resolution_survives_later_reviewer_response() -> None:
    finding = make_finding("f_human").model_copy(
        update={
            "human_resolution": HumanResolutionStatus.ACCEPTED,
            "interpretation_status": InterpretationStatus.RESOLVED,
        }
    )
    merged = merge_findings({}, finding)
    later = make_finding("f_human").model_copy(
        update={"title": "Reviewer revised the heading."}
    )
    updated = merge_findings(merged, later)
    current = updated["f_human"].current
    assert current.human_resolution == HumanResolutionStatus.ACCEPTED
    assert current.interpretation_status == InterpretationStatus.RESOLVED
    assert current.title == "Reviewer revised the heading."


def test_checkpoint_restoration_preserves_identities_and_decisions(sample_document) -> None:
    from datetime import datetime, timezone

    from contract_analysis.core.models import DecisionType, HumanDecision, HumanReviewItem, IssueType

    serializer = build_checkpoint_serializer()
    state = initial_review_state(sample_document, analysis_id="analysis-checkpoint")
    finding = make_finding("f_check").model_copy(
        update={
            "human_resolution": HumanResolutionStatus.PROVIDED,
            "interpretation_status": InterpretationStatus.RESOLVED,
        }
    )
    state["findings"] = merge_findings({}, finding)
    item = HumanReviewItem(
        review_id="review_checkpoint",
        related_finding_ids=["f_check"],
        related_rule_ids=["GEN-01"],
        issue_type=IssueType.AMBIGUITY,
        title="Checkpoint item",
        explanation="Stored for resume.",
    )
    decision = HumanDecision(
        review_id="review_checkpoint",
        decision_type=DecisionType.PROVIDE_INTERPRETATION,
        selected_interpretation="The parties confirmed the 30-day reading.",
        justification="Counsel confirmed.",
        reviewer="reviewer-1",
        timestamp=datetime.now(timezone.utc),
    )
    state["human_review_items"] = {item.review_id: item}
    state["human_decisions"] = {decision.review_id: decision}
    restored = serializer.loads_typed(serializer.dumps_typed(state))
    assert restored["analysis_id"] == "analysis-checkpoint"
    assert restored["findings"]["f_check"].current.finding_id == "f_check"
    assert restored["findings"]["f_check"].current.human_resolution == HumanResolutionStatus.PROVIDED
    assert restored["human_review_items"]["review_checkpoint"].related_finding_ids == ["f_check"]
    assert restored["human_decisions"]["review_checkpoint"].selected_interpretation.startswith(
        "The parties confirmed"
    )
