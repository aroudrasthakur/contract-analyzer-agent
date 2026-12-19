"""Reviewer calculator, page lookup, and exact-text tools."""

from __future__ import annotations

import json

import pytest

from contract_analysis.core.models import Document, ExtractionStatus, Page, ToolCall
from contract_analysis.core.state import initial_review_state
from contract_analysis.tools.executor import ReviewToolExecutor
from contract_analysis.tools.review import ReviewToolsImpl, review_tool_schemas

DOC_ID = "ef" * 32
PAGE = "Section 4. Fees. The monthly fee is $1,200.00 and the setup fee is $300.00."


@pytest.fixture
def document() -> Document:
    return Document(
        document_id=DOC_ID,
        filename="tools-inline.pdf",
        page_count=1,
        pages=[Page(page_number=1, text=PAGE, extraction_status=ExtractionStatus.COMPLETE)],
    )


def test_find_exact_text_ignores_page_markers(document: Document) -> None:
    from contract_analysis.ingestion.lookup import find_quote_matches

    matches = find_quote_matches(
        document,
        "[PAGE 1]\nSection 4. Fees. The monthly fee is $1,200.00",
    )
    assert len(matches) == 1
    assert matches[0].page_slice == "Section 4. Fees. The monthly fee is $1,200.00"


def test_recover_citation_matches_extracts_embedded_source_quote(document: Document) -> None:
    from contract_analysis.ingestion.lookup import recover_citation_matches

    matches = recover_citation_matches(
        document,
        "Page 1, Section 4: 'The monthly fee is $1,200.00 and the setup fee is $300.00.'",
        page_number=1,
    )
    assert len(matches) == 1
    assert matches[0].page_slice == "The monthly fee is $1,200.00 and the setup fee is $300.00."


def test_absence_commentary_is_not_treated_as_source_quote(document: Document) -> None:
    from contract_analysis.agents.review_parse import ground_quote
    from contract_analysis.agents.review_schemas import EvidenceQuoteDraft

    grounded = ground_quote(
        document,
        EvidenceQuoteDraft(
            local_evidence_ref="E-ABSENCE",
            page_number=1,
            exact_quote="Pages 1-2: No indemnity language found.",
        ),
    )
    assert grounded == []


def test_review_tool_schemas_are_limited() -> None:
    names = {schema["function"]["name"] for schema in review_tool_schemas()}
    assert names == {"calculate", "lookup_page", "find_exact_text"}
    calc = next(schema for schema in review_tool_schemas() if schema["function"]["name"] == "calculate")
    assert "expression" not in calc["function"]["parameters"]["properties"]
    assert set(calc["function"]["parameters"]["properties"]["operation"]["enum"]) >= {
        "add",
        "subtract",
        "multiply",
        "divide",
        "percentage",
    }


def test_calculator_returns_explicit_fields() -> None:
    tools = ReviewToolsImpl()
    payload = json.loads(
        tools.calculate("percentage", {"amount": "1200.00", "rate": "10", "currency": "USD"})
    )
    assert payload["operation"] == "percentage"
    assert payload["inputs"]["amount"] == "1200.00"
    assert payload["result"] == "120.00"
    assert payload["units"]
    assert payload["error"] is None


def test_calculator_reports_errors_without_eval() -> None:
    tools = ReviewToolsImpl()
    payload = json.loads(tools.calculate("divide", {"a": "1", "b": "0"}))
    assert payload["error"]
    assert payload["result"] == ""
    rejected = json.loads(tools.calculate("eval", {"expression": "1+1"}))
    assert rejected["error"]


def test_lookup_page_returns_text_and_status(document: Document) -> None:
    tools = ReviewToolsImpl()
    payload = json.loads(tools.lookup_page(document, 1))
    assert payload["ok"] is True
    assert payload["page_number"] == 1
    assert payload["extraction_status"] == "COMPLETE"
    assert payload["text"] == PAGE
    missing = json.loads(tools.lookup_page(document, 9))
    assert missing["ok"] is False


def test_find_exact_text_returns_offsets(document: Document) -> None:
    tools = ReviewToolsImpl()
    matches = tools.find_exact_text(document, "setup fee is $300.00")
    assert len(matches) == 1
    assert matches[0].page_number == 1
    assert matches[0].exact_quote == "setup fee is $300.00"
    assert PAGE[matches[0].start_offset : matches[0].end_offset] == matches[0].exact_quote


@pytest.mark.asyncio
async def test_executor_correlates_tool_call_id(document: Document) -> None:
    state = initial_review_state(document)
    executor = ReviewToolExecutor()
    result = await executor.execute(
        ToolCall(tool_call_id="call_1", name="lookup_page", arguments={"page_number": 1}),
        state,
    )
    assert result.tool_call_id == "call_1"
    assert result.ok
    unknown = await executor.execute(
        ToolCall(tool_call_id="call_x", name="hybrid_search", arguments={"query": "fees"}),
        state,
    )
    assert unknown.ok is False
    assert unknown.tool_call_id == "call_x"
