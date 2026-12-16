"""Typed deterministic calculator (no eval)."""

from __future__ import annotations

from calendar import monthrange
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

REGISTERED_CALCULATOR_OPERATIONS = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "percentage",
        "percentage_change",
        "recurring_total",
        "simple_interest",
        "compound_interest",
        "add_calendar_days",
        "subtract_calendar_days",
        "date_difference",
        "add_months",
        "subtract_months",
        "add_years",
        "subtract_years",
        "add_business_days",
        "subtract_business_days",
    }
)

_OPERATIONS = REGISTERED_CALCULATOR_OPERATIONS


class DayAdjustmentConvention(StrEnum):
    LAST_DAY_OF_MONTH = "last_day_of_month"
    FIRST_DAY_OF_NEXT_MONTH = "first_day_of_next_month"
    FAIL = "fail"


class BusinessCalendar(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    working_weekdays: list[int] = Field(
        default_factory=lambda: [0, 1, 2, 3, 4],
        description="Monday=0 .. Sunday=6",
    )
    holidays: list[date] = Field(default_factory=list)

    @field_validator("working_weekdays")
    @classmethod
    def valid_weekdays(cls, value: list[int]) -> list[int]:
        for day in value:
            if day < 0 or day > 6:
                raise ValueError("working_weekdays entries must be between 0 and 6")
        return value


class CalculatorResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str
    inputs: dict[str, Any]
    result: str
    unit: str | None = None
    currency: str | None = None
    explanation: str
    warnings: list[str] = Field(default_factory=list)


class CalculatorError(ValueError):
    """Raised for invalid calculator requests."""


class Calculator:
    """Explicit-operation calculator using Decimal and ISO dates."""

    def compute(self, operation: str, operands: dict[str, Any]) -> CalculatorResult:
        op = operation.strip().lower()
        if op not in _OPERATIONS:
            raise CalculatorError(f"unsupported operation: {operation}")
        handler = getattr(self, f"_op_{op}")
        return handler(dict(operands))

    def _decimal(self, value: Any, *, field: str) -> Decimal:
        try:
            return Decimal(str(value))
        except (InvalidOperation, ValueError) as exc:
            raise CalculatorError(f"invalid decimal for {field}") from exc

    def _parse_date(self, value: Any, *, field: str) -> date:
        if isinstance(value, date):
            return value
        try:
            return date.fromisoformat(str(value))
        except ValueError as exc:
            raise CalculatorError(f"invalid ISO date for {field}") from exc

    def _quantize_money(self, amount: Decimal) -> str:
        return str(amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def _op_add(self, operands: dict[str, Any]) -> CalculatorResult:
        left = self._decimal(operands["a"], field="a")
        right = self._decimal(operands["b"], field="b")
        currency = operands.get("currency")
        if operands.get("currency_a") and operands.get("currency_b"):
            if operands["currency_a"] != operands["currency_b"]:
                raise CalculatorError("cannot add amounts with different currencies")
            currency = operands["currency_a"]
        result = left + right
        return CalculatorResult(
            operation="add",
            inputs=operands,
            result=self._quantize_money(result),
            currency=currency,
            unit="money",
            explanation="Added two decimal amounts.",
        )

    def _op_subtract(self, operands: dict[str, Any]) -> CalculatorResult:
        left = self._decimal(operands["a"], field="a")
        right = self._decimal(operands["b"], field="b")
        result = left - right
        return CalculatorResult(
            operation="subtract",
            inputs=operands,
            result=self._quantize_money(result),
            currency=operands.get("currency"),
            unit="money",
            explanation="Subtracted second amount from first.",
        )

    def _op_multiply(self, operands: dict[str, Any]) -> CalculatorResult:
        left = self._decimal(operands["a"], field="a")
        right = self._decimal(operands["b"], field="b")
        result = left * right
        return CalculatorResult(
            operation="multiply",
            inputs=operands,
            result=str(result),
            unit=operands.get("unit"),
            explanation="Multiplied two decimal operands.",
        )

    def _op_divide(self, operands: dict[str, Any]) -> CalculatorResult:
        left = self._decimal(operands["a"], field="a")
        right = self._decimal(operands["b"], field="b")
        if right == 0:
            raise CalculatorError("division by zero")
        result = left / right
        return CalculatorResult(
            operation="divide",
            inputs=operands,
            result=str(result),
            unit=operands.get("unit"),
            explanation="Divided first operand by second.",
        )

    def _op_percentage(self, operands: dict[str, Any]) -> CalculatorResult:
        amount = self._decimal(operands["amount"], field="amount")
        rate = self._decimal(operands["rate"], field="rate")
        result = amount * (rate / Decimal("100"))
        return CalculatorResult(
            operation="percentage",
            inputs=operands,
            result=self._quantize_money(result),
            currency=operands.get("currency"),
            unit="money",
            explanation="Computed rate percent of amount.",
        )

    def _op_percentage_change(self, operands: dict[str, Any]) -> CalculatorResult:
        old = self._decimal(operands["old_value"], field="old_value")
        new = self._decimal(operands["new_value"], field="new_value")
        if old == 0:
            raise CalculatorError("percentage change undefined when old_value is zero")
        change = ((new - old) / old) * Decimal("100")
        return CalculatorResult(
            operation="percentage_change",
            inputs=operands,
            result=str(change),
            unit="percent",
            explanation="Computed percentage change from old_value to new_value.",
        )

    def _op_recurring_total(self, operands: dict[str, Any]) -> CalculatorResult:
        amount = self._decimal(operands["amount"], field="amount")
        periods = int(operands["periods"])
        if periods < 0:
            raise CalculatorError("periods must be >= 0")
        result = amount * Decimal(periods)
        return CalculatorResult(
            operation="recurring_total",
            inputs=operands,
            result=self._quantize_money(result),
            currency=operands.get("currency"),
            unit="money",
            explanation="Multiplied recurring amount by number of periods.",
        )

    def _op_simple_interest(self, operands: dict[str, Any]) -> CalculatorResult:
        principal = self._decimal(operands["principal"], field="principal")
        rate = self._decimal(operands["annual_rate"], field="annual_rate")
        years = self._decimal(operands["years"], field="years")
        interest = principal * (rate / Decimal("100")) * years
        return CalculatorResult(
            operation="simple_interest",
            inputs=operands,
            result=self._quantize_money(interest),
            currency=operands.get("currency"),
            unit="money",
            explanation="Applied simple interest formula.",
        )

    def _op_compound_interest(self, operands: dict[str, Any]) -> CalculatorResult:
        principal = self._decimal(operands["principal"], field="principal")
        rate = self._decimal(operands["annual_rate"], field="annual_rate")
        years = self._decimal(operands["years"], field="years")
        frequency = operands.get("compounding_frequency")
        if not frequency:
            raise CalculatorError(
                "compound_interest requires explicit compounding_frequency"
            )
        n = Decimal(str(frequency))
        if n <= 0:
            raise CalculatorError("compounding_frequency must be positive")
        amount = principal * (Decimal("1") + (rate / Decimal("100")) / n) ** (
            n * years
        )
        interest = amount - principal
        return CalculatorResult(
            operation="compound_interest",
            inputs=operands,
            result=self._quantize_money(interest),
            currency=operands.get("currency"),
            unit="money",
            explanation="Applied compound interest with explicit compounding frequency.",
        )

    def _adjust_day(
        self, year: int, month: int, day: int, convention: DayAdjustmentConvention
    ) -> date:
        max_day = monthrange(year, month)[1]
        if day <= max_day:
            return date(year, month, day)
        if convention == DayAdjustmentConvention.FAIL:
            raise CalculatorError(
                "calendar day does not exist; provide adjustment_convention"
            )
        if convention == DayAdjustmentConvention.LAST_DAY_OF_MONTH:
            return date(year, month, max_day)
        if month == 12:
            return date(year + 1, 1, 1)
        return date(year, month + 1, 1)

    def _shift_months(
        self,
        value: date,
        *,
        months: int,
        convention: DayAdjustmentConvention,
    ) -> date:
        total = value.month - 1 + months
        year = value.year + total // 12
        month = total % 12 + 1
        return self._adjust_day(year, month, value.day, convention)

    def _op_add_calendar_days(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        days = int(operands["days"])
        end = start + timedelta(days=days)
        return CalculatorResult(
            operation="add_calendar_days",
            inputs=operands,
            result=end.isoformat(),
            unit="date",
            explanation="Added calendar days.",
        )

    def _op_subtract_calendar_days(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        days = int(operands["days"])
        end = start - timedelta(days=days)
        return CalculatorResult(
            operation="subtract_calendar_days",
            inputs=operands,
            result=end.isoformat(),
            unit="date",
            explanation="Subtracted calendar days.",
        )

    def _op_date_difference(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["start_date"], field="start_date")
        end = self._parse_date(operands["end_date"], field="end_date")
        delta = (end - start).days
        return CalculatorResult(
            operation="date_difference",
            inputs=operands,
            result=str(delta),
            unit="days",
            explanation="Computed signed calendar-day difference.",
        )

    def _parse_convention(self, operands: dict[str, Any]) -> DayAdjustmentConvention:
        raw = operands.get("adjustment_convention", DayAdjustmentConvention.FAIL)
        return DayAdjustmentConvention(str(raw))

    def _op_add_months(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        months = int(operands["months"])
        convention = self._parse_convention(operands)
        end = self._shift_months(start, months=months, convention=convention)
        return CalculatorResult(
            operation="add_months",
            inputs=operands,
            result=end.isoformat(),
            unit="date",
            explanation="Added months with explicit day adjustment convention.",
        )

    def _op_subtract_months(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        months = int(operands["months"])
        convention = self._parse_convention(operands)
        end = self._shift_months(start, months=-months, convention=convention)
        return CalculatorResult(
            operation="subtract_months",
            inputs=operands,
            result=end.isoformat(),
            unit="date",
            explanation="Subtracted months with explicit day adjustment convention.",
        )

    def _op_add_years(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        years = int(operands["years"])
        convention = self._parse_convention(operands)
        end = self._shift_months(start, months=years * 12, convention=convention)
        return CalculatorResult(
            operation="add_years",
            inputs=operands,
            result=end.isoformat(),
            unit="date",
            explanation="Added years with explicit day adjustment convention.",
        )

    def _op_subtract_years(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        years = int(operands["years"])
        convention = self._parse_convention(operands)
        end = self._shift_months(start, months=-years * 12, convention=convention)
        return CalculatorResult(
            operation="subtract_years",
            inputs=operands,
            result=end.isoformat(),
            unit="date",
            explanation="Subtracted years with explicit day adjustment convention.",
        )

    def _business_calendar(self, operands: dict[str, Any]) -> BusinessCalendar:
        if "business_calendar" not in operands:
            raise CalculatorError(
                "business-day operations require explicit business_calendar"
            )
        data = operands["business_calendar"]
        if isinstance(data, BusinessCalendar):
            return data
        return BusinessCalendar.model_validate(data)

    def _is_business_day(self, value: date, calendar: BusinessCalendar) -> bool:
        if value.weekday() not in calendar.working_weekdays:
            return False
        return value not in calendar.holidays

    def _shift_business_days(
        self, start: date, days: int, calendar: BusinessCalendar
    ) -> date:
        if days == 0:
            return start
        step = 1 if days > 0 else -1
        remaining = abs(days)
        current = start
        while remaining:
            current += timedelta(days=step)
            if self._is_business_day(current, calendar):
                remaining -= 1
        return current

    def _op_add_business_days(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        days = int(operands["days"])
        calendar = self._business_calendar(operands)
        end = self._shift_business_days(start, days, calendar)
        return CalculatorResult(
            operation="add_business_days",
            inputs={**operands, "business_calendar": calendar.model_dump(mode="json")},
            result=end.isoformat(),
            unit="date",
            explanation="Added business days using supplied calendar definition.",
        )

    def _op_subtract_business_days(self, operands: dict[str, Any]) -> CalculatorResult:
        start = self._parse_date(operands["date"], field="date")
        days = int(operands["days"])
        calendar = self._business_calendar(operands)
        end = self._shift_business_days(start, -days, calendar)
        return CalculatorResult(
            operation="subtract_business_days",
            inputs={**operands, "business_calendar": calendar.model_dump(mode="json")},
            result=end.isoformat(),
            unit="date",
            explanation="Subtracted business days using supplied calendar definition.",
        )