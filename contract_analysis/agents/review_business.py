"""Business validation for a schema-valid structured review."""

from __future__ import annotations

import re
from typing import Any

from contract_analysis.agents.review_schemas import StructuredReview
from contract_analysis.core.models import FindingStatus, Severity
from contract_analysis.core.state import ReviewState
from contract_analysis.rules import registry

_GENERIC_EXCLUSION = re.compile(
    r"^(?:n/?a|not applicable\.?|marked not applicable\.?)$",
    re.IGNORECASE,
)
_MISSING_LANGUAGE = re.compile(
    r"\b(?:missing|not found|not present|absent|no (?:such )?language|"
    r"cannot find|unable to locate|does not contain)\b",
    re.IGNORECASE,
)


def is_correction_turn(state: ReviewState) -> bool:
    if (state.get("validation_feedback") or "").strip():
        return True
    if state.get("human_decisions"):
        return True
    if state.get("rule_applicability") or state.get("rule_outcomes") or state.get("findings"):
        return True
    return False


def validate_review_business(
    draft: StructuredReview,
    state: ReviewState,
) -> list[str]:
    errors: list[str] = []
    correction = is_correction_turn(state)
    errors.extend(_duplicate_and_unknown_rules(draft))
    errors.extend(_mandatory_and_exclusion_checks(draft))
    errors.extend(_finding_checks(draft, state))
    errors.extend(_reference_checks(draft, state))
    errors.extend(_company_policy_checks(draft, state))
    if not correction:
        errors.extend(_initial_coverage_checks(draft))
    return errors


def _duplicate_and_unknown_rules(draft: StructuredReview) -> list[str]:
    errors: list[str] = []
    for collection_name, rows in (
        ("rule_applicability", draft.rule_applicability),
        ("rule_outcomes", draft.rule_outcomes),
    ):
        seen: set[str] = set()
        for index, row in enumerate(rows):
            if row.rule_id not in registry.ALL_GENERAL_RULE_IDS:
                errors.append(f"{collection_name}[{index}].rule_id: unknown rule identifier {row.rule_id}.")
            if row.rule_id in seen:
                errors.append(f"{collection_name}[{index}].rule_id: duplicate rule identifier {row.rule_id}.")
            seen.add(row.rule_id)
    return errors


def _mandatory_and_exclusion_checks(draft: StructuredReview) -> list[str]:
    errors: list[str] = []
    outcomes = {item.rule_id: item for item in draft.rule_outcomes}
    for index, row in enumerate(draft.rule_applicability):
        if row.rule_id in registry.MANDATORY_RULE_IDS and not row.applicable:
            errors.append(
                f"rule_applicability[{index}].applicable: mandatory rule {row.rule_id} cannot be not applicable."
            )
        if not row.applicable:
            reason = row.applicability_reason.strip()
            if _GENERIC_EXCLUSION.match(reason):
                errors.append(
                    _exclusion_repair_error(
                        index,
                        row.rule_id,
                        reason,
                        "generic exclusion is not a justified applicability decision.",
                    )
                )
            elif _reason_is_missing_language_only(reason):
                errors.append(
                    _exclusion_repair_error(
                        index,
                        row.rule_id,
                        reason,
                        "missing language is not sufficient justification for exclusion.",
                    )
                )
        outcome = outcomes.get(row.rule_id)
        if outcome is None:
            continue
        if row.applicable and outcome.classification == FindingStatus.NOT_APPLICABLE:
            errors.append(
                f"rule_outcomes: applicable rule {row.rule_id} cannot have classification NOT_APPLICABLE."
            )
        if (not row.applicable) and outcome.classification != FindingStatus.NOT_APPLICABLE:
            errors.append(
                f"rule_outcomes: excluded rule {row.rule_id} must have classification NOT_APPLICABLE."
            )
        if row.rule_id in registry.MANDATORY_RULE_IDS and outcome.classification == FindingStatus.NOT_APPLICABLE:
            errors.append(
                f"rule_outcomes: mandatory rule {row.rule_id} cannot be NOT_APPLICABLE."
            )
    return errors


def _finding_checks(draft: StructuredReview, state: ReviewState) -> list[str]:
    errors: list[str] = []
    seen: set[str] = set()
    known_findings = set((state.get("findings") or {}).keys())
    for index, finding in enumerate(draft.findings):
        prefix = f"findings[{index}]"
        if finding.finding_id in seen:
            errors.append(f"{prefix}.finding_id: duplicate finding identifier {finding.finding_id}.")
        seen.add(finding.finding_id)
        known_findings.add(finding.finding_id)
        if finding.status == FindingStatus.NOT_APPLICABLE:
            errors.append(
                f"{prefix}.status: NOT_APPLICABLE is a rule exclusion and must not create a substantive finding."
            )
        if finding.status == FindingStatus.CLEAR and finding.severity != Severity.NONE:
            errors.append(f"{prefix}.severity: CLEAR findings must use severity NONE.")
        if finding.status == FindingStatus.RISK_IDENTIFIED and finding.severity == Severity.NONE:
            errors.append(f"{prefix}.severity: RISK_IDENTIFIED requires severity above NONE.")
        if finding.status == FindingStatus.RISK_IDENTIFIED and not finding.evidence:
            errors.append(f"{prefix}.evidence: RISK_IDENTIFIED requires at least one quotation.")
        if finding.status in {FindingStatus.MISSING, FindingStatus.NOT_APPLICABLE} and finding.severity not in {
            Severity.NONE,
            Severity.LOW,
        }:
            errors.append(f"{prefix}.severity: {finding.status} allows severity NONE or LOW only.")
        if finding.rule_id in registry.MANDATORY_RULE_IDS and finding.status == FindingStatus.NOT_APPLICABLE:
            errors.append(f"{prefix}.status: mandatory rule {finding.rule_id} cannot be NOT_APPLICABLE.")
    return errors


def _reference_checks(draft: StructuredReview, state: ReviewState) -> list[str]:
    errors: list[str] = []
    finding_ids = {item.finding_id for item in draft.findings}
    finding_ids.update((state.get("findings") or {}).keys())
    for index, outcome in enumerate(draft.rule_outcomes):
        for finding_id in outcome.finding_ids:
            if finding_id not in finding_ids:
                errors.append(
                    f"rule_outcomes[{index}].finding_ids: unknown finding identifier {finding_id}."
                )
    seen_verification: set[str] = set()
    for index, result in enumerate(draft.verification_results):
        if result.finding_id not in finding_ids:
            errors.append(
                f"verification_results[{index}].finding_id: unknown finding identifier {result.finding_id}."
            )
        if result.finding_id in seen_verification:
            errors.append(
                f"verification_results[{index}].finding_id: duplicate verification result for {result.finding_id}."
            )
        seen_verification.add(result.finding_id)
    return errors


def _company_policy_checks(draft: StructuredReview, state: ReviewState) -> list[str]:
    errors: list[str] = []
    policies = state.get("company_policies") or []
    allowed = {getattr(item, "policy_id", None) for item in policies}
    allowed.discard(None)
    for index, finding in enumerate(draft.findings):
        for policy_id in finding.company_policy_ids:
            if not allowed:
                errors.append(
                    f"findings[{index}].company_policy_ids: no company policy is loaded, so {policy_id} is not permitted."
                )
            elif policy_id not in allowed:
                errors.append(
                    f"findings[{index}].company_policy_ids: unknown company policy identifier {policy_id}."
                )
    return errors


def _initial_coverage_checks(draft: StructuredReview) -> list[str]:
    errors: list[str] = []
    assigned = [item.rule_id for item in draft.rule_applicability]
    completed = [item.rule_id for item in draft.rule_outcomes]
    for rule_id in sorted(registry.ALL_GENERAL_RULE_IDS):
        if assigned.count(rule_id) != 1:
            errors.append(f"rule_applicability: initial review must include {rule_id} exactly once.")
        if completed.count(rule_id) != 1:
            errors.append(f"rule_outcomes: initial review must include {rule_id} exactly once.")
    return errors


def _reason_is_missing_language_only(reason: str) -> bool:
    text = (reason or "").strip()
    if not text:
        return True
    return bool(_MISSING_LANGUAGE.search(text)) and "scope" not in text.lower()


def _short_reason(reason: str) -> str:
    text = " ".join((reason or "").split())
    if len(text) > 160:
        return text[:157] + "..."
    return text


def _exclusion_repair_error(index: int, rule_id: str, reason: str, problem: str) -> str:
    return (
        f"rule_applicability[{index}].applicability_reason: {problem} "
        f"Rule {rule_id}. Rejected reason: {_short_reason(reason)}. "
        f"Repair by giving a positive scope reason for {rule_id}, "
        f"or mark {rule_id} applicable and review it."
    )


def format_business_errors(errors: list[str]) -> str:
    return "structured review output failed business validation:\n" + "\n".join(errors)
