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

_MONTHLY_FEE = re.compile(
    r"(?P<currency>USD|EUR|GBP|\$|€|£)?\s*(?P<amount>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?:per month|/month|a month|monthly)",
    re.IGNORECASE,
)
_TERM_MONTHS = re.compile(
    r"(?P<months>\d+)\s*-?\s*month(?:s)?(?:\s+initial)?\s+term",
    re.IGNORECASE,
)
_TOTAL_RECURRING = re.compile(
    r"total(?:\s+recurring)?(?:\s+service)?\s+fees?.{0,80}?"
    r"(?P<currency>USD|EUR|GBP|\$|€|£)?\s*(?P<amount>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)",
    re.IGNORECASE | re.DOTALL,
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
    fee_match = _MONTHLY_FEE.search(text)
    term_match = _TERM_MONTHS.search(text)
    total_match = _TOTAL_RECURRING.search(text)
    if fee_match is None or term_match is None or total_match is None:
        return None
    fee = parse_money(fee_match.group(0))
    total = parse_money(total_match.group(0))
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
    if len(evidence) < 2:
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
        severity=Severity.HIGH,
        reasoning=(
            f"Deterministic multiplication of the recurring rate and term length "
            f"differs from the stated total by {difference} {total[1]}."
        ),
        evidence=evidence,
        related_criterion_ids=["FIN-04-C02", "FIN-04-C05"],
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
        materiality=Materiality.MATERIAL,
        materiality_justification="A stated total that disagrees with rate times duration is a material pricing discrepancy.",
        verification_status=Verdict.SUPPORTED,
        recommended_action="Confirm the intended recurring total or correct the stated amount.",
    )
