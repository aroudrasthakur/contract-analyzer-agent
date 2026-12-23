"""Python-derived interpretation status, independent of classification."""

from __future__ import annotations

from contract_analysis.core.models import (
    Finding,
    FindingStatus,
    HumanResolutionStatus,
    InterpretationStatus,
)


_DECIDED = {
    HumanResolutionStatus.ACCEPTED,
    HumanResolutionStatus.PROVIDED,
}
_CLOSED_HUMAN = {
    HumanResolutionStatus.ACCEPTED,
    HumanResolutionStatus.PROVIDED,
    HumanResolutionStatus.UNRESOLVED,
}


def competing_interpretation_count(finding: Finding) -> int:
    return len([item for item in finding.alternative_interpretations if str(item).strip()])


def derive_interpretation_status(finding: Finding) -> InterpretationStatus:
    """Derive interpretation status from competing readings and human decisions.

    Classification alone is not enough. A RISK_IDENTIFIED finding with two
    competing interpretations is UNRESOLVED.
    """
    if finding.human_resolution in _DECIDED:
        return InterpretationStatus.RESOLVED
    if competing_interpretation_count(finding) >= 2 or finding.status == FindingStatus.AMBIGUOUS:
        return InterpretationStatus.UNRESOLVED
    return InterpretationStatus.NOT_REQUIRED


def apply_interpretation_status(finding: Finding) -> Finding:
    derived = derive_interpretation_status(finding)
    if finding.interpretation_status == derived:
        return finding
    return finding.model_copy(update={"interpretation_status": derived})


def human_review_closed(finding: Finding) -> bool:
    return finding.human_resolution in _CLOSED_HUMAN


def needs_human_interpretation(finding: Finding) -> bool:
    """True when unresolved interpretation still needs a human decision."""
    if human_review_closed(finding):
        return False
    status = derive_interpretation_status(finding)
    if status != InterpretationStatus.UNRESOLVED:
        return False
    return finding.human_resolution in {
        HumanResolutionStatus.NOT_REQUIRED,
        HumanResolutionStatus.PENDING,
    }


def finding_materially_changed(prior: Finding, current: Finding) -> bool:
    """True when classification, interpretation, observation, or evidence changed."""
    if prior.status != current.status:
        return True
    if prior.observation != current.observation:
        return True
    if list(prior.alternative_interpretations) != list(current.alternative_interpretations):
        return True
    if _evidence_fingerprint(prior) != _evidence_fingerprint(current):
        return True
    if derive_interpretation_status(prior) != derive_interpretation_status(current):
        return True
    return False


def _evidence_fingerprint(finding: Finding) -> tuple[tuple[int, str], ...]:
    rows = [*finding.evidence, *finding.related_evidence, *finding.conflicting_evidence]
    return tuple((item.page_number, item.exact_quote) for item in rows)
