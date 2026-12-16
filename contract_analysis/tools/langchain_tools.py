"""LangChain tool bindings for the deterministic calculator."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.tools.calculator import Calculator, CalculatorError, CalculatorResult


class CalculatorToolInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str = Field(description="Registered calculator operation name.")
    operands: dict[str, Any] = Field(
        default_factory=dict,
        description="Operation-specific operands using decimal strings and ISO dates.",
    )


def build_calculator_tool(calculator: Calculator | None = None) -> StructuredTool:
    calc = calculator or Calculator()

    def _run(operation: str, operands: dict[str, Any]) -> dict[str, Any]:
        try:
            result: CalculatorResult = calc.compute(operation, operands)
            return result.model_dump(mode="json")
        except CalculatorError as exc:
            return {
                "operation": operation,
                "inputs": operands,
                "error": str(exc),
            }

    return StructuredTool.from_function(
        func=_run,
        name="contract_calculator",
        description=(
            "Deterministic financial/date calculator. "
            "Supports explicit registered operations only; no free-form expressions."
        ),
        args_schema=CalculatorToolInput,
    )