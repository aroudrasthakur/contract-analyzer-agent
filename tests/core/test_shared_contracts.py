"""Shared Phase 1 contracts: independent statuses, verification, and updates."""

from __future__ import annotations

from contract_analysis.core.models import (
    CitationMatchStatus,
    Confidence,
    Finding,
    FindingStatus,
    HumanResolutionStatus,
    InterpretationStatus,
    RuleOutcome,
    Severity,
    UNSCOPED_FINDING_RULE_ID,
    Verdict,
    VerificationResult,
    current_semantic_verification,
)
from contract_analysis.core.reducers import (
    merge_findings,
    merge_rule_outcomes,
    merge_verification_results,
)
from contract_analysis.core.state import build_checkpoint_serializer, initial_review_state
from tests.core.conftest import make_finding


def test_ambiguous_finding_with_supported_verification_is_valid() -> None:
    finding = make_finding("amb-supported").model_copy(
        update={
            "status": FindingStatus.AMBIGUOUS,
            "severity": Severity.MEDIUM,
            "verification_status": Verdict.SUPPORTED,
            "human_resolution": HumanResolutionStatus.NOT_REQUIRED,
            "interpretation_status": InterpretationStatus.UNRESOLVED,
        }
    )
    result = VerificationResult(
        finding_id=finding.finding_id,
        verdict=Verdict.SUPPORTED,
        explanation="The quoted language supports that two readings remain open.",
    )
    assert finding.status == FindingStatus.AMBIGUOUS
    assert current_semantic_verification(finding, {finding.finding_id: result}) == Verdict.SUPPORTED
    assert finding.human_resolution == HumanResolutionStatus.NOT_REQUIRED


def test_canonical_verification_prefers_stored_result() -> None:
    finding = make_finding("f-verify").model_copy(
        update={"verification_status": Verdict.AMBIGUOUS}
    )
    stored = VerificationResult(
        finding_id="f-verify",
        verdict=Verdict.SUPPORTED,
        explanation="Evidence supports the claimed issue.",
    )
    assert current_semantic_verification(finding, {"f-verify": stored}) == Verdict.SUPPORTED
    assert current_semantic_verification(finding, {}) == Verdict.AMBIGUOUS
    assert current_semantic_verification(finding) == Verdict.AMBIGUOUS


def test_status_dimensions_remain_independent() -> None:
    finding = make_finding("f-risk", status=FindingStatus.RISK_IDENTIFIED, with_evidence=True)
    finding = finding.model_copy(
        update={
            "confidence": Confidence.HIGH,
            "verification_status": Verdict.PARTIALLY_SUPPORTED,
            "human_resolution": HumanResolutionStatus.PENDING,
            "interpretation_status": InterpretationStatus.NOT_REQUIRED,
        }
    )
    evidence = finding.evidence[0].model_copy(
        update={"citation_match": CitationMatchStatus.EXACT}
    )
    finding = finding.model_copy(update={"evidence": [evidence]})
    assert finding.status == FindingStatus.RISK_IDENTIFIED
    assert finding.severity == Severity.MEDIUM
    assert finding.confidence == Confidence.HIGH
    assert finding.evidence[0].citation_match == CitationMatchStatus.EXACT
    assert finding.verification_status == Verdict.PARTIALLY_SUPPORTED
    assert finding.interpretation_status == InterpretationStatus.NOT_REQUIRED
    assert finding.human_resolution == HumanResolutionStatus.PENDING


def test_unscoped_finding_does_not_invent_a_rule_id() -> None:
    finding = Finding(
        finding_id="open-1",
        rule_id=UNSCOPED_FINDING_RULE_ID,
        title="Unscoped commercial observation",
        observation="The agreement contains a commercial term outside the rulebook.",
        status=FindingStatus.UNVERIFIED,
        severity=Severity.LOW,
        reasoning="The reviewer recorded the observation without assigning a rule.",
    )
    assert finding.rule_id == ""
    assert finding.rule_ids == []
    assert finding.interpretation_status == InterpretationStatus.NOT_REQUIRED


def test_legacy_finding_payload_loads_with_contract_defaults() -> None:
    payload = make_finding("legacy").model_dump(mode="json")
    payload.pop("interpretation_status")
    restored = Finding.model_validate(payload)
    assert restored.interpretation_status == InterpretationStatus.NOT_REQUIRED
    assert restored.human_resolution == HumanResolutionStatus.NOT_REQUIRED
    assert restored.verification_status is None


def test_omitted_records_are_preserved_and_returned_records_replace() -> None:
    first = make_finding("keep")
    second = make_finding("replace")
    merged = merge_findings(None, [first, second])
    revised = second.model_copy(update={"title": "Replaced title"})
    merged = merge_findings(merged, [revised])
    assert set(merged) == {"keep", "replace"}
    assert merged["keep"].current.title == first.title
    assert merged["replace"].current.title == "Replaced title"
    assert merged["replace"].current_revision == 2

    outcomes = merge_rule_outcomes(
        None,
        [RuleOutcome(rule_id="GEN-01", classification=FindingStatus.CLEAR, finding_ids=["keep"])],
    )
    outcomes = merge_rule_outcomes(
        outcomes,
        [RuleOutcome(rule_id="GEN-02", classification=FindingStatus.CLEAR, finding_ids=[])],
    )
    assert outcomes["GEN-01"].finding_ids == ["keep"]
    assert outcomes["GEN-02"].finding_ids == []

    verification = merge_verification_results(
        None,
        [
            VerificationResult(
                finding_id="keep",
                verdict=Verdict.SUPPORTED,
                explanation="first",
            )
        ],
    )
    verification = merge_verification_results(
        verification,
        [
            VerificationResult(
                finding_id="keep",
                verdict=Verdict.UNSUPPORTED,
                explanation="replacement",
            )
        ],
    )
    assert verification["keep"].verdict == Verdict.UNSUPPORTED


def test_empty_finding_update_does_not_remove_existing_records() -> None:
    merged = merge_findings(None, make_finding("stay"))
    merged = merge_findings(merged, [])
    assert list(merged) == ["stay"]


def test_checkpoint_round_trip_keeps_new_finding_defaults(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    state = initial_review_state(sample_document, analysis_id="contract-checkpoint")
    state["findings"] = merge_findings({}, make_finding("finding_a"))
    restored = serializer.loads_typed(serializer.dumps_typed(state))
    finding = restored["findings"]["finding_a"].current
    assert finding.interpretation_status == InterpretationStatus.NOT_REQUIRED
    assert finding.human_resolution == HumanResolutionStatus.NOT_REQUIRED
