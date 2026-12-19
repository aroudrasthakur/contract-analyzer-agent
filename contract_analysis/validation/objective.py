"""Objective checks that do not replace semantic interpretation."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any

_MONEY = re.compile(
    r"(?P<currency>USD|EUR|GBP|\$|€|£)?\s*(?P<amount>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_AMBIGUOUS_DATE = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def parse_money(value: str) -> tuple[Decimal, str] | None:
    text = (value or "").strip()
    if not text:
        return None
    match = _MONEY.search(text.replace(" ", ""))
    if not match:
        match = _MONEY.search(text)
    if not match:
        return None
    raw = match.group("amount").replace(",", "")
    try:
        amount = Decimal(raw)
    except InvalidOperation:
        return None
    if not amount.is_finite():
        return None
    token = (match.group("currency") or "USD").upper()
    currency = {"$": "USD", "€": "EUR", "£": "GBP"}.get(token, token)
    if len(currency) != 3:
        currency = "USD"
    return amount, currency


def money_equal(left: str, right: str) -> bool | None:
    parsed_left = parse_money(left)
    parsed_right = parse_money(right)
    if parsed_left is None or parsed_right is None:
        return None
    if parsed_left[1] != parsed_right[1]:
        return False
    return parsed_left[0] == parsed_right[0]


def parse_iso_date(value: str) -> date | None:
    text = (value or "").strip()
    if _AMBIGUOUS_DATE.match(text):
        return None
    if not _ISO_DATE.match(text):
        return None
    year, month, day = (int(part) for part in text.split("-"))
    try:
        return date(year, month, day)
    except ValueError:
        return None


def duration_compatible(left_unit: str, right_unit: str) -> bool:
    left = (left_unit or "").strip().lower()
    right = (right_unit or "").strip().lower()
    calendar = {"day", "days", "calendar day", "calendar days"}
    business = {"business day", "business days"}
    months = {"month", "months"}
    if left in calendar and right in calendar:
        return True
    if left in business and right in business:
        return True
    if left in months and right in months:
        return True
    return left == right and bool(left)


def compare_numeric_obligations(
    *,
    left_value: str,
    right_value: str,
    comparable: bool,
) -> dict[str, Any]:
    """Confirm a numeric difference only after the model says comparison is appropriate."""
    if not comparable:
        return {
            "comparable": False,
            "difference": None,
            "note": "Python does not treat unrelated obligations as contradictory.",
        }
    left = parse_money(left_value)
    right = parse_money(right_value)
    if left is None or right is None:
        return {"comparable": True, "difference": None, "note": "values are not objective money amounts"}
    if left[1] != right[1]:
        return {
            "comparable": True,
            "difference": None,
            "note": "currencies differ and no conversion rate was supplied",
        }
    return {
        "comparable": True,
        "difference": str(left[0] - right[0]),
        "equal": left[0] == right[0],
        "note": "objective numeric comparison of model-designated comparable obligations",
    }
