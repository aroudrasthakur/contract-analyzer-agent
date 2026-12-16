"""Calculator correctness tests."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from contract_analysis.tools.calculator import (
    BusinessCalendar,
    Calculator,
    CalculatorError,
    DayAdjustmentConvention,
)


@pytest.fixture
def calculator() -> Calculator:
    return Calculator()


def test_decimal_precision_add(calculator: Calculator) -> None:
    result = calculator.compute(
        "add",
        {"a": "0.1", "b": "0.2", "currency": "USD"},
    )
    assert result.result == "0.30"


def test_divide_by_zero_rejected(calculator: Calculator) -> None:
    with pytest.raises(CalculatorError):
        calculator.compute("divide", {"a": "1", "b": "0"})


def test_month_end_requires_convention(calculator: Calculator) -> None:
    with pytest.raises(CalculatorError):
        calculator.compute(
            "add_months",
            {"date": "2024-01-31", "months": 1},
        )
    ok = calculator.compute(
        "add_months",
        {
            "date": "2024-01-31",
            "months": 1,
            "adjustment_convention": DayAdjustmentConvention.LAST_DAY_OF_MONTH,
        },
    )
    assert ok.result == "2024-02-29"


def test_business_days_require_calendar(calculator: Calculator) -> None:
    with pytest.raises(CalculatorError):
        calculator.compute(
            "add_business_days",
            {"date": "2024-01-01", "days": 1},
        )
    calendar = BusinessCalendar(
        working_weekdays=[0, 1, 2, 3, 4],
        holidays=[date(2024, 1, 1)],
    )
    result = calculator.compute(
        "add_business_days",
        {
            "date": "2024-01-01",
            "days": 1,
            "business_calendar": calendar.model_dump(mode="json"),
        },
    )
    assert result.result == "2024-01-02"


def test_compound_interest_requires_frequency(calculator: Calculator) -> None:
    with pytest.raises(CalculatorError):
        calculator.compute(
            "compound_interest",
            {"principal": "1000", "annual_rate": "5", "years": "1"},
        )


def test_percentage_change(calculator: Calculator) -> None:
    result = calculator.compute(
        "percentage_change",
        {"old_value": "100", "new_value": "125"},
    )
    assert Decimal(result.result) == Decimal("25")