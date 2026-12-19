"""Provider-boundary and deterministic recovery regressions. No live API."""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from contract_analysis.agents.provider_schema import provider_response_format
from contract_analysis.agents.review_parse import parse_structured_response
from contract_analysis.api.serialize import serialize_analysis
from contract_analysis.core.models import AnalysisRunStatus, FindingStatus
from contract_analysis.graph.execution import start_review
from contract_analysis.rules.registry import MANDATORY_RULE_IDS
from contract_analysis.runtime.llm_gateway import OpenAIReviewModel
from tests.integration.review_helpers import (
    complete_review_payload, repair_omitted_rules, targeted_repair_payload, write_contract_pdf,
)
from tests.integration.test_orchestration import _settings


class MockCompletions:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        message = SimpleNamespace(content=json.dumps(reply), tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                               model=kwargs["model"], usage=None)


async def run(tmp_path, *responses):
    pdf = tmp_path / "contract.pdf"
    write_contract_pdf(pdf)
    settings = _settings(tmp_path)
    mock = MockCompletions(responses)
    client = SimpleNamespace(chat=SimpleNamespace(completions=mock))
    result = await start_review(
        pdf_path=pdf, settings=settings,
        review_model=OpenAIReviewModel(settings, client=client),
        interactive=False, analysis_id="provider-repair-regression",
    )
    return result, mock.calls


def schema_name(call):
    return call["response_format"]["json_schema"]["name"]


@pytest.mark.parametrize("name", ["ReviewResponse", "TargetedReviewResponse", "InvestigationResponse"])
def test_provider_schema_is_strict_and_closed(name):
    format_ = provider_response_format(name)
    assert format_["type"] == "json_schema"
    assert format_["json_schema"]["strict"] is True
    root = format_["json_schema"]["schema"]
    assert root["type"] == "object"

    def inspect(schema):
        if isinstance(schema, dict):
            assert "default" not in schema
            if schema.get("type") == "object":
                assert schema["additionalProperties"] is False
                assert set(schema["required"]) == set(schema["properties"])
            for value in schema.values():
                inspect(value)
        elif isinstance(schema, list):
            for value in schema:
                inspect(value)

    inspect(root)
    compact, full = root["$defs"]["CriterionAssessmentDraft"]["anyOf"]
    assert len(compact["properties"]) == 7
    assert len(full["properties"]) > 7
    input_values = root["$defs"]["CalculationRecord"]["properties"]["input_values"]
    assert input_values["type"] == "array"


def test_wire_optional_null_and_calculation_array_are_decoded():
    payload = complete_review_payload()
    payload["extracted_facts"] = None
    finding = payload["findings"][0]
    finding["calculation_records"] = [
        {"operation": "addition", "input_values": [{"key": "x", "value": "1"},
                                                   {"key": "y", "value": "2"}],
         "result": "3", "unit": None, "currency": None, "supporting_evidence": None}
    ]
    parsed, error = parse_structured_response(json.dumps(payload), schema_name="ReviewResponse")
    assert error is None, error
    assert parsed.extracted_facts == []
    assert parsed.findings[0].calculation_records[0].input_values == {"x": "1", "y": "2"}

    payload["findings"][0]["calculation_records"][0]["input_values"] += [{"key": "x", "value": "9"}]
    parsed, error = parse_structured_response(json.dumps(payload), schema_name="ReviewResponse")
    assert parsed is None and "key/value" in error


@pytest.mark.asyncio
async def test_initial_parse_failure_retries_same_schema_with_actionable_feedback(tmp_path):
    state, calls = await run(tmp_path, {"findings": []}, {"findings": []}, complete_review_payload())
    assert state["run_status"] == AnalysisRunStatus.COMPLETE
    assert [schema_name(call) for call in calls] == ["ReviewResponse"] * 3
    for call in calls[1:]:
        assert call["response_format"]["json_schema"]["strict"]
        assert call["parallel_tool_calls"] is False
        latest_feedback = call["messages"][-1]["content"]
        assert "STRUCTURED OUTPUT PARSING FAILURE" in latest_feedback
        assert "contract_type" in latest_feedback
        assert "Return a ReviewResponse" in latest_feedback
        assert "Return a TargetedReviewResponse" not in latest_feedback


@pytest.mark.asyncio
async def test_permanently_malformed_response_is_bounded_and_explained(tmp_path):
    state, calls = await run(tmp_path, {"findings": []}, {"findings": []}, {"findings": []})
    assert state["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert len(calls) == 3
    diagnostics = serialize_analysis(state, analysis_id=state["analysis_id"])["analysis_diagnostics"]
    assert "STRUCTURED_OUTPUT_PARSE_ERROR" in diagnostics["reason_codes"]
    assert "TARGETED_BUDGET_EXHAUSTED" in diagnostics["reason_codes"]


@pytest.mark.asyncio
async def test_malformed_targeted_response_retries_targeted_schema(tmp_path):
    initial = complete_review_payload(omit_rules=["CMP-04"])
    state, calls = await run(tmp_path, initial, {"not_a_repair": True}, repair_omitted_rules("CMP-04"))
    assert state["run_status"] == AnalysisRunStatus.COMPLETE
    assert [schema_name(call) for call in calls] == [
        "ReviewResponse", "TargetedReviewResponse", "TargetedReviewResponse"
    ]
    assert "not_a_repair" in calls[-1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_mandatory_exclusion_can_be_repaired(tmp_path):
    original = complete_review_payload()
    excluded = deepcopy(original)
    rule_id = sorted(MANDATORY_RULE_IDS)[0]
    group = next(group for group in excluded["rulebook_assessments"] if group["rule_id"] == rule_id)
    for row in group["criterion_assessments"]:
        row.update(applicability="NOT_APPLICABLE", proposed_outcome="NOT_APPLICABLE",
                   reasoning="Incorrectly excluded", evidence_refs=[])
    corrected = next(group["criterion_assessments"] for group in original["rulebook_assessments"]
                     if group["rule_id"] == rule_id)
    repair = targeted_repair_payload(corrected_criterion_assessments=corrected, evidence=original["evidence"])
    state, calls = await run(tmp_path, excluded, repair)
    assert state["run_status"] == AnalysisRunStatus.COMPLETE
    assert state["rule_outcomes"][rule_id].classification == FindingStatus.CLEAR
    assert state["rule_applicability"][rule_id].applicable
    assert all(row["criterion_id"] in calls[1]["messages"][-1]["content"] for row in corrected)


@pytest.mark.asyncio
async def test_two_repairs_update_rule_summaries_and_finish_complete(tmp_path):
    state, calls = await run(
        tmp_path, complete_review_payload(omit_rules=["CMP-04", "CMP-05"]),
        repair_omitted_rules("CMP-04"), repair_omitted_rules("CMP-05")
    )
    assert state["run_status"] == AnalysisRunStatus.COMPLETE
    assert len(calls) == 3
    assert state["targeted_rounds"] == 2
    for rid in ("CMP-04", "CMP-05"):
        assert state["rule_outcomes"][rid].classification == FindingStatus.CLEAR
        assert state["rule_applicability"][rid].applicable
    assert state["final_report"].incomplete_coverage is False
    assert state["routing_decision"].reason_codes == ["REVIEW_PROCESSED"]


def test_json_body_cannot_be_interpreted_as_provider_tool_call():
    from contract_analysis.runtime.llm_gateway import review_turn_from_completion
    reply = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps({"tool_calls": [
            {"tool_call_id": "c1", "name": "lookup_page", "arguments": {"page_number": 1}}
        ]}), tool_calls=[]), finish_reason="stop")])
    turn, outcome = review_turn_from_completion(reply, schema_name="ReviewResponse")
    assert not turn.tool_calls
    assert outcome == "schema_failed"


def test_provider_truncated_response_is_reported_for_retry():
    from contract_analysis.runtime.llm_gateway import review_turn_from_completion
    reply = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content='{"findings":', tool_calls=[]), finish_reason="length")])
    turn, outcome = review_turn_from_completion(reply, schema_name="ReviewResponse")
    assert "truncated" in turn.response_problem
    assert outcome == "schema_failed"
