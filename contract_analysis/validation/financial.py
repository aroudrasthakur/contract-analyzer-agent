"""Deterministic financial relationship checks over extracted contract text."""

from __future__ import annotations

import re
from decimal import Decimal

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    CalculationRecord,
    Document,
    Evidence,
    Finding,
    FindingSource,
    FindingStatus,
    Materiality,
    Severity,
    Verdict,
)
from contract_analysis.ingestion.lookup import locate_quote_offsets
from contract_analysis.tools.calculator import Calculator
from contract_analysis.validation.objective import parse_money

_CURRENCY = r"(?:USD|EUR|GBP|\$|€|£)"
_AMOUNT = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MONEY_CAPTURE = rf"(?P<currency>{_CURRENCY})\s*(?P<amount>{_AMOUNT})(?![\d,]|\.\d)"
_MONTHLY_FEE = re.compile(rf"{_MONEY_CAPTURE}\s*(?:per\s+month|/month|a\s+month|monthly)\b", re.I)
_TERM_MONTHS = re.compile(r"(?P<months>\d+)\s*-?\s*months?(?:\s+initial)?\s+term\b", re.I)
_TOTAL_RECURRING = re.compile(
    rf"total\s+recurring(?:\s+service)?\s+fees?\b[^.;]{{0,80}}?{_MONEY_CAPTURE}",
    re.I,
)
# A local arithmetic checker is deliberately conservative. The LLM still reviews
# variable rates, discounts, multiple plans, and other nontrivial fee structures.
_MODIFIER = re.compile(
    r"\b(?:discount\w*|prorat\w*|prepay\w*|prepaid|credit\w*|rebate\w*|"
    r"tier\w*|escalat\w*|increas\w*|decreas\w*|adjust\w*|variable|"
    r"conditional|unless|provided that|subject to|up to|ranging|excluding|excluding tax)\b",
    re.I,
)


def _page_for_quote(document: Document, quote: str) -> Evidence | None:
    for page in document.pages:
        located = locate_quote_offsets(document, page_number=page.page_number, exact_quote=quote)
        if located is None:
            continue
        start, end = located
        return Evidence(
            document_id=document.document_id,
            page_number=page.page_number,
            exact_quote=page.text[start:end],
            start_offset=start,
            end_offset=end,
        )
    return None


def detect_recurring_fee_discrepancy(document: Document) -> Finding | None:
    """Compare monthly rate × term length against a stated recurring total."""
    text = "\n".join(page.text for page in document.pages)
    fees, terms, totals = [list(pattern.finditer(text))
                           for pattern in (_MONTHLY_FEE, _TERM_MONTHS, _TOTAL_RECURRING)]
    # Do not join unrelated first matches from different sections.
    if not (len(fees) == len(terms) == len(totals) == 1):
        return None
    fee_match, term_match, total_match = fees[0], terms[0], totals[0]
    if not (fee_match.end() <= term_match.start() <= term_match.end() <= total_match.start()):
        return None
    connector = text[fee_match.end():term_match.start()]
    if not re.fullmatch(r"\s*(?:for|over|during)\s+(?:(?:the|a|an)\s+)?", connector, re.I):
        return None
    if total_match.start() - term_match.end() > 120 or total_match.end() - fee_match.start() > 450:
        return None
    # All inputs must be within the same clearly connected fee clause.
    following = text[term_match.end():total_match.start()]
    if not re.fullmatch(r"[.\s]*(?:the\s+)?", following, re.I):
        return None
    if _MODIFIER.search(text[max(0, fee_match.start()-160):min(len(text), total_match.end()+160)]):
        return None
    if total_match.start() < term_match.end():
        return None
    fee = parse_money(fee_match.group("currency") + fee_match.group("amount"))
    total = parse_money(total_match.group("currency") + total_match.group("amount"))
    if fee is None or total is None or fee[1] != total[1]:
        return None
    months = Decimal(term_match.group("months"))
    computed = Calculator().compute(
        "recurring_total",
        {"amount": str(fee[0]), "periods": str(int(months)), "currency": total[1]},
    )
    expected = Decimal(str(computed.result))
    if expected == total[0]:
        return None
    evidence = []
    for quote in (fee_match.group(0), term_match.group(0), total_match.group(0)):
        item = _page_for_quote(document, quote)
        if item is not None:
            evidence.append(item)
    if len(evidence) != 3 or len({item.page_number for item in evidence}) != 1:
        return None
    difference = abs(expected - total[0])
    finding_id = stable_id("finding", document.document_id, "FIN-04", "recurring-total")
    return Finding(
        finding_id=finding_id,
        rule_id="FIN-04",
        rule_ids=["FIN-04"],
        title="Recurring fee total does not match rate times duration",
        observation=(
            f"The stated recurring total {total[0]} {total[1]} does not equal "
            f"{fee[0]} × {months} = {expected}."
        ),
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        reasoning=(
            f"Deterministic multiplication of the recurring rate and term length "
            f"differs from the stated total by {difference} {total[1]}."
        ),
        evidence=evidence,
        related_criterion_ids=["FIN-04-C02"],
        calculation_records=[
            CalculationRecord(
                operation="recurring_total",
                input_values={"amount": str(fee[0]), "periods": str(int(months)), "currency": total[1]},
                result=str(computed.result),
                unit=total[1],
                currency=total[1],
            )
        ],
        finding_source=FindingSource.RULEBOOK,
        local_finding_reference="deterministic-recurring-total",
        materiality=Materiality.UNKNOWN,
        materiality_justification="The arithmetic discrepancy is objective; contractual materiality depends on the commercial context.",
        verification_status=Verdict.SUPPORTED,
        recommended_action="Confirm the intended recurring total or correct the stated amount.",
    )
