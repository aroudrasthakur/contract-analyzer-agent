"""LangChain-compatible tool definitions and permission sets."""

from __future__ import annotations

from typing import Any

from contract_analysis.core.models import SpecialistRole
from contract_analysis.tools.calculator import REGISTERED_CALCULATOR_OPERATIONS

TOOL_HYBRID_SEARCH = "hybrid_search"
TOOL_SEMANTIC_SEARCH = "semantic_search"
TOOL_KEYWORD_SEARCH = "keyword_search"
TOOL_LOOKUP_CLAUSE = "lookup_clause"
TOOL_GET_CHUNK = "get_chunk"
TOOL_CALCULATOR = "calculator"

ALL_RETRIEVAL_TOOLS = frozenset(
    {
        TOOL_HYBRID_SEARCH,
        TOOL_SEMANTIC_SEARCH,
        TOOL_KEYWORD_SEARCH,
        TOOL_LOOKUP_CLAUSE,
        TOOL_GET_CHUNK,
    }
)

SPECIALIST_WITH_CALCULATOR: frozenset[str] = ALL_RETRIEVAL_TOOLS | {TOOL_CALCULATOR}

VERIFICATION_TOOLS: frozenset[str] = ALL_RETRIEVAL_TOOLS | {TOOL_CALCULATOR}

COMPLETENESS_TOOLS: frozenset[str] = ALL_RETRIEVAL_TOOLS

TOOL_PERMISSIONS: dict[SpecialistRole, frozenset[str]] = {
    SpecialistRole.FINANCIAL: SPECIALIST_WITH_CALCULATOR,
    SpecialistRole.OBLIGATIONS: SPECIALIST_WITH_CALCULATOR,
    SpecialistRole.LEGAL_RISK: SPECIALIST_WITH_CALCULATOR,
    SpecialistRole.LIFECYCLE: SPECIALIST_WITH_CALCULATOR,
    SpecialistRole.COMPLETENESS: COMPLETENESS_TOOLS,
}

SEARCH_TOOL_NAMES = frozenset(
    {TOOL_HYBRID_SEARCH, TOOL_SEMANTIC_SEARCH, TOOL_KEYWORD_SEARCH}
)

def allowed_tools_for_role(role: SpecialistRole) -> frozenset[str]:
    return TOOL_PERMISSIONS[role]


def allowed_tools_for_verification() -> frozenset[str]:
    return VERIFICATION_TOOLS


def tool_schemas_for(names: frozenset[str]) -> list[dict[str, Any]]:
    """OpenAI function schemas for the authorized tool subset."""
    schemas: list[dict[str, Any]] = []
    search_params = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query text."},
            "top_k": {
                "type": "integer",
                "description": "Maximum number of chunks to return.",
                "minimum": 1,
                "maximum": 20,
            },
            "section_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional section id filter.",
            },
            "page_numbers": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional page number filter.",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }
    for name in sorted(names):
        if name in SEARCH_TOOL_NAMES:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": f"Search contract chunks ({name}).",
                        "parameters": search_params,
                    },
                }
            )
        elif name == TOOL_LOOKUP_CLAUSE:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": "Fetch all chunks for a section id in the current contract.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "section_id": {"type": "string"},
                            },
                            "required": ["section_id"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        elif name == TOOL_GET_CHUNK:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": "Fetch a single chunk by id from the current contract.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "chunk_id": {"type": "string"},
                            },
                            "required": ["chunk_id"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
        elif name == TOOL_CALCULATOR:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": (
                            "Deterministic calculator for amounts, percentages, and dates. "
                            "Use decimal strings for money (operands a/b for add/subtract/multiply/"
                            "divide; amount and rate for percentage; start_date and end_date ISO "
                            "strings for date_difference; see each operation in the registry)."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "operation": {
                                    "type": "string",
                                    "enum": sorted(REGISTERED_CALCULATOR_OPERATIONS),
                                },
                                "operands": {
                                    "type": "object",
                                    "description": "Operation-specific operands (decimal strings, ISO dates).",
                                },
                            },
                            "required": ["operation", "operands"],
                            "additionalProperties": False,
                        },
                    },
                }
            )
    return schemas


def validate_tool_args(name: str, args: dict[str, Any]) -> None:
    if name in SEARCH_TOOL_NAMES:
        if not isinstance(args.get("query"), str) or not args["query"].strip():
            raise ValueError("query must be a non-empty string")
        top_k = args.get("top_k", 5)
        if not isinstance(top_k, int) or top_k < 1 or top_k > 20:
            raise ValueError("top_k must be an integer between 1 and 20")
    elif name == TOOL_LOOKUP_CLAUSE:
        if not isinstance(args.get("section_id"), str) or not args["section_id"].strip():
            raise ValueError("section_id must be a non-empty string")
    elif name == TOOL_GET_CHUNK:
        if not isinstance(args.get("chunk_id"), str) or not args["chunk_id"].strip():
            raise ValueError("chunk_id must be a non-empty string")
    elif name == TOOL_CALCULATOR:
        op = args.get("operation")
        if op not in REGISTERED_CALCULATOR_OPERATIONS:
            raise ValueError(f"unsupported calculator operation: {op!r}")
        if not isinstance(args.get("operands"), dict):
            raise ValueError("operands must be an object")
    else:
        raise ValueError(f"unknown tool: {name!r}")