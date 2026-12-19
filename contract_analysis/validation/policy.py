"""Deterministic company policy evaluation helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from contract_analysis.core.models import (
    CompanyPolicy,
    FinancialAmount,
    Finding,
    FindingStatus,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.state import ReviewState

_STRUCTURED_PREFIX = re.compile(
    r"^POLICY_CHECK:(?P<field>[\w.]+)\|(?P<op>eq|ne|gt|gte|lt|lte|in|contains)\|(?P<value>.+)$",
    re.IGNORECASE,
)


class PolicyOutcome(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class PolicyEvaluation:
    policy_id: str
    outcome: PolicyOutcome
    explanation: str
    requirement_index: int | None = None
    requirement: str = ""
    evidence_summary: str = ""
    reasoning: str = ""
    evidence_quotes: tuple[str, ...] = field(default_factory=tuple)


def _parse_date(value: str) -> date | None:
    text = value.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _parse_decimal(value: str) -> Decimal | None:
    cleaned = value.strip().replace(",", "").replace("$", "")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def compare_values(
    left: object,
    operator: str,
    right: object,
) -> bool | None:
    """Return comparison result, or None when operands are not comparable."""
    op = operator.lower()
    if op == "eq":
        if isinstance(left, FinancialAmount) and isinstance(right, FinancialAmount):
            if left.currency != right.currency:
                return None
        return left == right
    if op == "ne":
        return left != right
    if op in ("gt", "gte", "lt", "lte"):
        if isinstance(left, FinancialAmount) and isinstance(right, FinancialAmount):
            if left.currency != right.currency:
                return None
            left_val, right_val = left.value, right.value
        elif isinstance(left, (Decimal, int, float)) and isinstance(
            right, (Decimal, int, float)
        ):
            left_val, right_val = Decimal(str(left)), Decimal(str(right))
        elif isinstance(left, date) and isinstance(right, date):
            left_val, right_val = left, right
        else:
            return None
        if op == "gt":
            return left_val > right_val
        if op == "gte":
            return left_val >= right_val
        if op == "lt":
            return left_val < right_val
        return left_val <= right_val
    if op == "in":
        if isinstance(right, (list, tuple, set, frozenset)):
            return left in right
        parts = [p.strip() for p in str(right).split(",")]
        return str(left) in parts
    if op == "contains":
        return str(right) in str(left)
    return None


def coerce_policy_operand(raw: str) -> object:
    text = raw.strip()
    if text.startswith("$") or (("." in text) and any(ch.isdigit() for ch in text)):
        money = _parse_decimal(text)
        if money is not None:
            return FinancialAmount(value=money, currency="USD")
    parsed_date = _parse_date(raw)
    if parsed_date is not None:
        return parsed_date
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if text.isdigit():
        return int(text)
    return text


def _evaluation(
    *,
    policy_id: str,
    outcome: PolicyOutcome,
    explanation: str,
    requirement: str = "",
    evidence_summary: str = "",
    reasoning: str = "",
    requirement_index: int | None = None,
    evidence_quotes: tuple[str, ...] = (),
) -> PolicyEvaluation:
    return PolicyEvaluation(
        policy_id=policy_id,
        outcome=outcome,
        explanation=explanation,
        requirement_index=requirement_index,
        requirement=requirement,
        evidence_summary=evidence_summary or explanation,
        reasoning=reasoning or explanation,
        evidence_quotes=evidence_quotes,
    )


def evaluate_structured_requirement(
    requirement: str,
    facts: dict[str, object],
) -> PolicyEvaluation:
    match = _STRUCTURED_PREFIX.match(requirement.strip())
    if not match:
        return _evaluation(
            policy_id="",
            outcome=PolicyOutcome.UNKNOWN,
            explanation=(
                "Semantic policy requirement; defer to review findings and verification."
            ),
            requirement=requirement,
            evidence_summary="No structured contractual fact was supplied for this semantic requirement.",
            reasoning=(
                "Semantic policy requirements cannot be decided by deterministic comparison alone."
            ),
        )
    field = match.group("field")
    op = match.group("op").lower()
    expected_raw = match.group("value")
    if field not in facts:
        return _evaluation(
            policy_id="",
            outcome=PolicyOutcome.UNKNOWN,
            explanation=f"Missing verified fact for field '{field}'.",
            requirement=requirement,
            evidence_summary=f"No verified contractual fact was available for '{field}'.",
            reasoning=f"Policy requirement '{requirement}' cannot be evaluated without '{field}'.",
        )
    actual = facts[field]
    expected = coerce_policy_operand(expected_raw)
    if isinstance(actual, FinancialAmount) and isinstance(expected, FinancialAmount):
        if actual.currency != expected.currency:
            return _evaluation(
                policy_id="",
                outcome=PolicyOutcome.UNKNOWN,
                explanation=(
                    f"Cannot compare {actual.currency} to {expected.currency} "
                    "without a conversion basis."
                ),
                requirement=requirement,
                evidence_summary=f"Fact '{field}' is {actual!r}.",
                reasoning="Currency mismatch prevents a deterministic policy comparison.",
            )
    result = compare_values(actual, op, expected)
    if result is None:
        return _evaluation(
            policy_id="",
            outcome=PolicyOutcome.UNKNOWN,
            explanation=f"Could not compare '{field}' using operator '{op}'.",
            requirement=requirement,
            evidence_summary=f"Fact '{field}' is {actual!r}.",
            reasoning=f"Operands for '{field}' were not comparable with operator '{op}'.",
        )
    outcome = PolicyOutcome.PASS if result else PolicyOutcome.FAIL
    explanation = (
        f"Fact '{field}' ({actual!r}) {op} {expected!r}: "
        f"{'satisfied' if result else 'violated'}."
    )
    return _evaluation(
        policy_id="",
        outcome=outcome,
        explanation=explanation,
        requirement=requirement,
        evidence_summary=f"Verified fact '{field}' = {actual!r}.",
        reasoning=explanation,
    )


def evaluate_company_policy(
    policy: CompanyPolicy,
    facts: dict[str, object],
    *,
    applicable: bool = True,
) -> list[PolicyEvaluation]:
    if not applicable:
        return [
            _evaluation(
                policy_id=policy.policy_id,
                outcome=PolicyOutcome.NOT_APPLICABLE,
                explanation=policy.applicability_guidance,
                requirement="; ".join(policy.requirements),
                evidence_summary="Policy applicability was determined from contract type, scope, or subject matter.",
                reasoning=policy.applicability_guidance,
            )
        ]
    results: list[PolicyEvaluation] = []
    for idx, requirement in enumerate(policy.requirements):
        ev = evaluate_structured_requirement(requirement, facts)
        results.append(
            _evaluation(
                policy_id=policy.policy_id,
                outcome=ev.outcome,
                explanation=ev.explanation,
                requirement=requirement,
                evidence_summary=ev.evidence_summary,
                reasoning=ev.reasoning,
                requirement_index=idx,
                evidence_quotes=ev.evidence_quotes,
            )
        )
    return results


def _finding_is_verified(
    finding_id: str,
    verification_results: dict[str, VerificationResult],
) -> bool:
    vr = verification_results.get(finding_id)
    if vr is None:
        return False
    return vr.verdict in (Verdict.SUPPORTED, Verdict.PARTIALLY_SUPPORTED)


def _finding_quotes(findings: list[Finding]) -> tuple[str, ...]:
    quotes: list[str] = []
    for finding in findings:
        for item in finding.evidence:
            if item.exact_quote and item.exact_quote not in quotes:
                quotes.append(item.exact_quote)
    return tuple(quotes)


def semantic_policy_outcome_from_findings(
    policy: CompanyPolicy,
    findings: list[Finding],
    verification_results: dict[str, VerificationResult],
) -> PolicyEvaluation:
    related = [
        finding
        for finding in findings
        if finding.rule_id == policy.policy_id or policy.policy_id in finding.company_policy_ids
    ]
    requirement = "; ".join(policy.requirements)
    quotes = _finding_quotes(related)
    evidence_summary = (
        "Cited contractual language: " + " | ".join(quotes)
        if quotes
        else "No contractual evidence was cited for this policy."
    )
    if not related:
        return _evaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.UNKNOWN,
            explanation="No review finding recorded for this policy.",
            requirement=requirement,
            evidence_summary=evidence_summary,
            reasoning="A policy outcome requires contractual evidence and a completed review of the requirement.",
        )
    ambiguous = [
        finding
        for finding in related
        if finding.status == FindingStatus.AMBIGUOUS
    ]
    if ambiguous:
        return _evaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.UNKNOWN,
            explanation=(
                f"Policy '{policy.name}' remains UNKNOWN because a related provision is ambiguous."
            ),
            requirement=requirement,
            evidence_summary=evidence_summary,
            reasoning=(
                "An ambiguous provision may require an UNKNOWN policy result until clarification is obtained."
            ),
            evidence_quotes=quotes,
        )
    failing = [
        finding
        for finding in related
        if finding.status == FindingStatus.RISK_IDENTIFIED
        and _finding_is_verified(finding.finding_id, verification_results)
    ]
    if failing:
        return _evaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.FAIL,
            explanation=(
                f"Verified finding(s) indicate policy '{policy.name}' is not met."
            ),
            requirement=requirement,
            evidence_summary=evidence_summary,
            reasoning=(
                f"Verified findings show that policy requirement '{requirement}' is not satisfied."
            ),
            evidence_quotes=quotes,
        )
    understood_but_unmet = [
        finding
        for finding in related
        if finding.status == FindingStatus.CLEAR
        and policy.policy_id in finding.company_policy_ids
        and _finding_is_verified(finding.finding_id, verification_results)
        and any(
            token in (finding.observation + " " + finding.reasoning).lower()
            for token in ("violat", "does not meet", "fails policy", "unmet", "exceeds")
        )
    ]
    if understood_but_unmet:
        return _evaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.FAIL,
            explanation=(
                f"The contract language is understood and does not satisfy policy '{policy.name}'."
            ),
            requirement=requirement,
            evidence_summary=evidence_summary,
            reasoning=(
                "A contract can contain a clearly understood provision while violating company policy."
            ),
            evidence_quotes=quotes,
        )
    clear = [
        finding
        for finding in related
        if finding.status in (FindingStatus.CLEAR, FindingStatus.NOT_APPLICABLE)
        and _finding_is_verified(finding.finding_id, verification_results)
    ]
    if clear and all(finding.status == FindingStatus.NOT_APPLICABLE for finding in clear):
        return _evaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.NOT_APPLICABLE,
            explanation=f"Verified findings treat policy '{policy.name}' as not applicable.",
            requirement=requirement,
            evidence_summary=evidence_summary,
            reasoning=policy.applicability_guidance,
            evidence_quotes=quotes,
        )
    if clear:
        return _evaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.PASS,
            explanation=f"Verified findings support satisfaction of '{policy.name}'.",
            requirement=requirement,
            evidence_summary=evidence_summary,
            reasoning=(
                f"Verified findings support satisfaction of policy requirement '{requirement}'."
            ),
            evidence_quotes=quotes,
        )
    return _evaluation(
        policy_id=policy.policy_id,
        outcome=PolicyOutcome.UNKNOWN,
        explanation="Policy-related findings are present but not independently verified.",
        requirement=requirement,
        evidence_summary=evidence_summary,
        reasoning="Unverified policy-related findings are insufficient for PASS or FAIL.",
        evidence_quotes=quotes,
    )


def evaluate_company_policies(
    state: ReviewState,
    *,
    structured_facts: dict[str, object] | None = None,
) -> list[PolicyEvaluation]:
    policies = state.get("company_policies") or []
    if not policies:
        return []
    findings = [
        rec.current for rec in (state.get("findings") or {}).values()
    ]
    verification = state.get("verification_results") or {}
    facts = structured_facts or {}
    outcomes: list[PolicyEvaluation] = []
    for policy in policies:
        structured = [r for r in policy.requirements if r.strip().startswith("POLICY_CHECK:")]
        if structured:
            for idx, req in enumerate(policy.requirements):
                if not req.strip().startswith("POLICY_CHECK:"):
                    continue
                ev = evaluate_structured_requirement(req, facts)
                outcomes.append(
                    _evaluation(
                        policy_id=policy.policy_id,
                        outcome=ev.outcome,
                        explanation=ev.explanation,
                        requirement=req,
                        evidence_summary=ev.evidence_summary,
                        reasoning=ev.reasoning,
                        requirement_index=idx,
                        evidence_quotes=ev.evidence_quotes,
                    )
                )
        else:
            outcomes.append(
                semantic_policy_outcome_from_findings(policy, findings, verification)
            )
    return outcomes
