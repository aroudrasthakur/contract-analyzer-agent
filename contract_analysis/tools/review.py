"""Direct document tools for the single review agent. No index or ranking."""

from __future__ import annotations

import json
from typing import Any

from contract_analysis.core.models import Document, Evidence, ExtractionStatus
from contract_analysis.ingestion.lookup import find_exact_text as ingest_find_exact_text
from contract_analysis.ingestion.lookup import lookup_page as ingest_lookup_page
from contract_analysis.tools.calculator import (
    REGISTERED_CALCULATOR_OPERATIONS,
    Calculator,
    CalculatorError,
)

TOOL_CALCULATE = "calculate"
TOOL_LOOKUP_PAGE = "lookup_page"
TOOL_FIND_EXACT_TEXT = "find_exact_text"

REVIEW_TOOL_NAMES = frozenset({TOOL_CALCULATE, TOOL_LOOKUP_PAGE, TOOL_FIND_EXACT_TEXT})

# Arithmetic and percentage operations required on the revised path.
REVIEW_CALCULATOR_OPERATIONS = frozenset(
    {
        "add",
        "subtract",
        "multiply",
        "divide",
        "percentage",
        "percentage_change",
        "recurring_total",
    }
)


def review_tool_schemas() -> list[dict[str, object]]:
    """OpenAI function schemas for the three reviewer tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": TOOL_CALCULATE,
                "description": (
                    "Deterministic Decimal calculator. No eval. "
                    "Operations: addition, subtraction, multiplication, division, "
                    "and percentage calculations. Return explicit inputs, operation, "
                    "result, units, and errors."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "operation": {
                            "type": "string",
                            "enum": sorted(REVIEW_CALCULATOR_OPERATIONS),
                        },
                        "operands": {
                            "type": "object",
                            "description": (
                                "Operation operands as decimal strings. "
                                "add/subtract/multiply/divide use a and b; "
                                "percentage uses amount and rate; "
                                "percentage_change uses old_value and new_value; "
                                "recurring_total uses amount and periods. "
                                "Unused operands must be null."
                            ),
                            "properties": {
                                "a": {"type": ["string", "null"]},
                                "b": {"type": ["string", "null"]},
                                "amount": {"type": ["string", "null"]},
                                "rate": {"type": ["string", "null"]},
                                "old_value": {"type": ["string", "null"]},
                                "new_value": {"type": ["string", "null"]},
                                "periods": {"type": ["string", "null"]},
                                "currency": {"type": ["string", "null"]},
                            },
                            "required": [
                                "a",
                                "b",
                                "amount",
                                "rate",
                                "old_value",
                                "new_value",
                                "periods",
                                "currency",
                            ],
                            "additionalProperties": False,
                        },
                    },
                    "required": ["operation", "operands"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": TOOL_LOOKUP_PAGE,
                "description": (
                    "Return original extracted text and extraction status for one "
                    "one-based page number."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "page_number": {
                            "type": "integer",
                            "minimum": 1,
                            "description": "One-based page number.",
                        }
                    },
                    "required": ["page_number"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": TOOL_FIND_EXACT_TEXT,
                "description": (
                    "Literal lookup against original page text. Returns matching "
                    "passages, page numbers, and source offsets. No ranking."
                ),
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Literal text to locate in original page text.",
                        }
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        },
    ]


class ReviewToolsImpl:
    """Concrete ReviewTools implementation using ingestion and the Decimal calculator."""

    def __init__(self, calculator: Calculator | None = None) -> None:
        self._calculator = calculator or Calculator()

    def calculate(self, operation: str, operands: dict[str, str]) -> str:
        op = (operation or "").strip().lower()
        payload: dict[str, Any] = {
            "operation": op,
            "inputs": dict(operands),
            "result": "",
            "unit": "",
            "units": "",
            "currency": "",
            "error": None,
        }
        if op not in REVIEW_CALCULATOR_OPERATIONS:
            payload["error"] = (
                f"unsupported operation: {operation}. "
                f"Allowed: {sorted(REVIEW_CALCULATOR_OPERATIONS)}"
            )
            return json.dumps(payload, default=str)
        if op not in REGISTERED_CALCULATOR_OPERATIONS:
            payload["error"] = f"operation is not registered: {operation}"
            return json.dumps(payload, default=str)
        try:
            computed = self._calculator.compute(op, dict(operands))
        except (CalculatorError, KeyError, TypeError, ValueError) as exc:
            payload["error"] = str(exc)
            return json.dumps(payload, default=str)
        unit = computed.unit or ""
        payload.update(
            {
                "operation": computed.operation,
                "inputs": {str(k): str(v) for k, v in computed.inputs.items()},
                "result": computed.result,
                "unit": unit,
                "units": unit,
                "currency": computed.currency or "",
                "explanation": computed.explanation,
                "warnings": list(computed.warnings),
                "error": None,
            }
        )
        return json.dumps(payload, default=str)

    def lookup_page(self, document: Document, page_number: int) -> str:
        if page_number < 1:
            return json.dumps(
                {
                    "ok": False,
                    "error": "page_number must be a one-based integer >= 1",
                    "page_number": page_number,
                }
            )
        try:
            text = ingest_lookup_page(document, page_number)
        except KeyError as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": str(exc),
                    "page_number": page_number,
                }
            )
        page = document.pages[page_number - 1]
        status = page.extraction_status
        return json.dumps(
            {
                "ok": True,
                "page_number": page.page_number,
                "extraction_status": status.value
                if isinstance(status, ExtractionStatus)
                else str(status),
                "text": text,
            }
        )

    def find_exact_text(self, document: Document, query: str) -> list[Evidence]:
        if not query or not str(query).strip():
            return []
        return ingest_find_exact_text(document, query)
