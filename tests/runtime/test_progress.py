"""Progress signature tests."""

from __future__ import annotations

from contract_analysis.core.models import FindingStatus, Severity, Verdict
from contract_analysis.runtime.progress import (
    ProgressTracker,
    finding_status_signature,
    verified_finding_signature,
)
from tests.core.conftest import make_finding
from contract_analysis.core.models import VerificationResult


def test_repeated_signatures_are_not_progress() -> None:
    finding = make_finding("f1", status=FindingStatus.CLEAR)
    sig = finding_status_signature(finding)
    tracker = ProgressTracker()
    assert tracker.observe([sig]) == 1
    assert tracker.observe([sig]) == 0


def test_verification_signature_counts_once() -> None:
    result = VerificationResult(
        finding_id="f1",
        verdict=Verdict.SUPPORTED,
        explanation="Evidence aligns.",
    )
    sig = verified_finding_signature(result)
    tracker = ProgressTracker()
    assert tracker.end_iteration(new_signatures=[sig]) is True
    assert tracker.end_iteration(new_signatures=[sig]) is False


def test_wording_change_without_status_is_duplicate_signature() -> None:
    first = make_finding("f1", status=FindingStatus.RISK_IDENTIFIED, severity=Severity.MEDIUM)
    second = first.model_copy(update={"observation": "Different wording only."})
    assert finding_status_signature(first) == finding_status_signature(second)