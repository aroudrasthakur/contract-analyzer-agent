"""Contracts for the single-reviewer state and finding fields."""

from __future__ import annotations

from contract_analysis.core.models import (
    ARCHITECTURE_VERSION,
    AnalysisPhase,
    AnalysisRunStatus,
    Confidence,
    Evidence,
    ExecutionMetrics,
    ExtractionWarning,
    FindingStatus,
    HumanResolutionStatus,
    InterpretationStatus,
    RuleOutcome,
    ToolCall,
    ToolResult,
)
from contract_analysis.core.reducers import merge_findings, merge_rule_outcomes, merge_tool_results
from contract_analysis.core.state import initial_review_state
from tests.core.conftest import make_finding


def test_review_state_starts_at_version_two(sample_document) -> None:
    state = initial_review_state(sample_document, recursion_limit=80)
    assert state["architecture_version"] == ARCHITECTURE_VERSION == "2"
    assert state["phase"] == AnalysisPhase.PARSE_DOCUMENT
    assert state["run_status"] == AnalysisRunStatus.IN_PROGRESS
    assert state["recursion_limit"] == 80
    assert state["execution_metrics"].recursion_limit == 80
    assert "max_llm_calls" not in ExecutionMetrics.model_fields


def test_finding_keeps_rule_id_and_confidence_independent() -> None:
    finding = make_finding("f1")
    assert finding.rule_id in finding.rule_ids
    assert finding.confidence == Confidence.LOW
    assert finding.verification_status is None
    assert finding.human_resolution == HumanResolutionStatus.NOT_REQUIRED
    assert finding.interpretation_status == InterpretationStatus.NOT_REQUIRED


def test_finding_merge_replaces_same_id() -> None:
    first = make_finding("same")
    revised = first.model_copy(update={"title": "Revised", "confidence": Confidence.HIGH})
    merged = merge_findings(None, first)
    merged = merge_findings(merged, revised)
    assert list(merged) == [first.finding_id]
    assert merged[first.finding_id].current.title == "Revised"
    assert merged[first.finding_id].current_revision == 2


def test_rule_and_tool_merges_are_keyed() -> None:
    outcomes = merge_rule_outcomes(
        None,
        [
            RuleOutcome(rule_id="GEN-01", classification=FindingStatus.CLEAR),
            RuleOutcome(rule_id="GEN-01", classification=FindingStatus.AMBIGUOUS, notes="later"),
        ],
    )
    assert list(outcomes) == ["GEN-01"]
    assert outcomes["GEN-01"].classification == FindingStatus.AMBIGUOUS
    tools = merge_tool_results(
        None,
        [
            ToolResult(tool_call_id="c1", name="lookup_page", content="page"),
            ToolResult(tool_call_id="c1", name="lookup_page", content="page again"),
        ],
    )
    assert tools["c1"].content == "page again"
    assert ToolCall(tool_call_id="c1", name="lookup_page").name == "lookup_page"


def test_page_citation_does_not_require_a_chunk_id(sample_document) -> None:
    quote = sample_document.pages[0].text[:12]
    evidence = Evidence(
        document_id=sample_document.document_id,
        page_number=1,
        exact_quote=quote,
        start_offset=0,
        end_offset=len(quote),
    )
    assert evidence.chunk_id == ""
    assert evidence.section_id == ""
    warning = ExtractionWarning(code="PARTIAL", message="partial extraction", page_number=1)
    assert warning.page_number == 1
