"""Deterministic company policy evaluation helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from contract_analysis.core.models import (
    CompanyPolicy,
    FinancialAmount,
    Finding,
    FindingRecord,
    FindingStatus,
    Verdict,
    VerificationResult,
)
from contract_analysis.core.state import AnalysisState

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


def evaluate_structured_requirement(
    requirement: str,
    facts: dict[str, object],
) -> PolicyEvaluation:
    match = _STRUCTURED_PREFIX.match(requirement.strip())
    if not match:
        return PolicyEvaluation(
            policy_id="",
            outcome=PolicyOutcome.UNKNOWN,
            explanation=(
                "Semantic policy requirement; defer to specialist findings and verification."
            ),
            requirement_index=None,
        )
    field = match.group("field")
    op = match.group("op").lower()
    expected_raw = match.group("value")
    if field not in facts:
        return PolicyEvaluation(
            policy_id="",
            outcome=PolicyOutcome.UNKNOWN,
            explanation=f"Missing verified fact for field '{field}'.",
        )
    actual = facts[field]
    expected = coerce_policy_operand(expected_raw)
    if isinstance(actual, FinancialAmount) and isinstance(expected, FinancialAmount):
        if actual.currency != expected.currency:
            return PolicyEvaluation(
                policy_id="",
                outcome=PolicyOutcome.UNKNOWN,
                explanation=(
                    f"Cannot compare {actual.currency} to {expected.currency} "
                    "without a conversion basis."
                ),
            )
    result = compare_values(actual, op, expected)
    if result is None:
        return PolicyEvaluation(
            policy_id="",
            outcome=PolicyOutcome.UNKNOWN,
            explanation=f"Could not compare '{field}' using operator '{op}'.",
        )
    outcome = PolicyOutcome.PASS if result else PolicyOutcome.FAIL
    return PolicyEvaluation(
        policy_id="",
        outcome=outcome,
        explanation=(
            f"Fact '{field}' ({actual!r}) {op} {expected!r}: "
            f"{'satisfied' if result else 'violated'}."
        ),
    )


def evaluate_company_policy(
    policy: CompanyPolicy,
    facts: dict[str, object],
    *,
    applicable: bool = True,
) -> list[PolicyEvaluation]:
    if not applicable:
        return [
            PolicyEvaluation(
                policy_id=policy.policy_id,
                outcome=PolicyOutcome.NOT_APPLICABLE,
                explanation=policy.applicability_guidance,
                requirement_index=None,
            )
        ]
    results: list[PolicyEvaluation] = []
    for idx, requirement in enumerate(policy.requirements):
        ev = evaluate_structured_requirement(requirement, facts)
        results.append(
            PolicyEvaluation(
                policy_id=policy.policy_id,
                outcome=ev.outcome,
                explanation=ev.explanation,
                requirement_index=idx,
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


def semantic_policy_outcome_from_findings(
    policy: CompanyPolicy,
    findings: list[Finding],
    verification_results: dict[str, VerificationResult],
) -> PolicyEvaluation:
    related = [f for f in findings if f.rule_id == policy.policy_id]
    if not related:
        return PolicyEvaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.UNKNOWN,
            explanation="No specialist finding recorded for this policy.",
        )
    failing = [
        f
        for f in related
        if f.status == FindingStatus.RISK_IDENTIFIED
        and _finding_is_verified(f.finding_id, verification_results)
    ]
    if failing:
        return PolicyEvaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.FAIL,
            explanation=(
                f"Verified finding(s) indicate policy '{policy.name}' is not met."
            ),
        )
    clear = [
        f
        for f in related
        if f.status in (FindingStatus.CLEAR, FindingStatus.NOT_APPLICABLE)
        and _finding_is_verified(f.finding_id, verification_results)
    ]
    if clear:
        return PolicyEvaluation(
            policy_id=policy.policy_id,
            outcome=PolicyOutcome.PASS,
            explanation=f"Verified findings support satisfaction of '{policy.name}'.",
        )
    return PolicyEvaluation(
        policy_id=policy.policy_id,
        outcome=PolicyOutcome.UNKNOWN,
        explanation="Policy-related findings are present but not independently verified.",
    )


def evaluate_company_policies(
    state: AnalysisState,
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
                    PolicyEvaluation(
                        policy_id=policy.policy_id,
                        outcome=ev.outcome,
                        explanation=ev.explanation,
                        requirement_index=idx,
                    )
                )
        else:
            outcomes.append(
                semantic_policy_outcome_from_findings(policy, findings, verification)
            )
    return outcomes