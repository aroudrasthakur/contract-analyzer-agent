"""Acceptance tests for deterministic review orchestration."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_analysis.agents.review_parse import parse_review_draft, parse_structured_response
from contract_analysis.agents.review_schemas import ReviewResponse, TargetedReviewResponse
from contract_analysis.rules.loader import expected_criterion_ids
from contract_analysis.core.config import Settings
from contract_analysis.core.models import (
    FindingStatus,
    HumanResolutionStatus,
    Materiality,
    OverallStatus,
    RoutingAction,
    ToolCall,
)
from contract_analysis.graph.routing import choose_route, schema_for_action
from contract_analysis.validation.escalation import evaluate_escalation, investigation_is_authorized
from tests.human_review.review_fixtures import review_finding, termination_document
from tests.integration.review_helpers import (
    LIABILITY_QUOTE,
    PARTY_QUOTE,
    FakeReviewModel,
    assistant_json,
    complete_review_payload,
    current_findings,
    finding_draft,
    finding_titled,
    human_ambiguity_payload,
    repair_omitted_rules,
    targeted_repair_payload,
    write_contract_pdf,
)
from tests.validation.conftest import record_for
from contract_analysis.core.state import initial_review_state
from contract_analysis.graph.execution import (
    get_pending_human_review_items,
    resume_review,
    start_review,
)
import json


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-review-graph",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        }
    )


def test_complete_initial_response_requires_full_coverage() -> None:
    draft, error = parse_review_draft(json.dumps(complete_review_payload()))
    assert error is None
    assert isinstance(draft, ReviewResponse)
    omitted, omitted_error = parse_review_draft(json.dumps(complete_review_payload(omit_rules=["CMP-05"])))
    assert omitted_error is None
    assert omitted is not None
    received = {
        item.criterion_id
        for rule in omitted.rulebook_assessments
        for item in rule.criterion_assessments
    }
    assert received < set(expected_criterion_ids())


def test_partial_repair_is_not_rejected_for_unrelated_criteria() -> None:
    parsed, error = parse_structured_response(
        json.dumps(repair_omitted_rules("CMP-05")),
        schema_name="TargetedReviewResponse",
    )
    assert error is None
    assert isinstance(parsed, TargetedReviewResponse)
    assert parsed.missing_criterion_assessments
    assert all(item.rule_id == "CMP-05" for item in parsed.missing_criterion_assessments)


def test_clear_criterion_does_not_require_finding_fields() -> None:
    payload = complete_review_payload()
    criterion = payload["rulebook_assessments"][0]["criterion_assessments"][0]
    assert criterion["proposed_outcome"] == "CLEAR"
    assert "severity" not in criterion
    assert "materiality" not in criterion
    draft, error = parse_review_draft(json.dumps(payload))
    assert error is None
    assert draft is not None


def test_generic_investigation_is_rejected() -> None:
    request = type(
        "Req",
        (),
        {
            "unresolved_question": "Please review the contract again",
            "reason": "increase confidence",
            "expected_source": "CONTRACT",
            "related_criterion_ids": ["RSK-01-C01"],
            "related_finding_references": ["F1"],
        },
    )()
    ok, code = investigation_is_authorized(request)
    assert ok is False
    assert code == "GENERIC_INVESTIGATION_REJECTED"


def test_unknown_materiality_is_handled_explicitly() -> None:
    document = termination_document()
    finding = review_finding(
        "f_unknown",
        document=document,
        quote="thirty (30) days written notice",
        page_number=1,
        section_id="4.1",
        status=FindingStatus.AMBIGUOUS,
        alternatives=["Thirty days controls.", "A different period controls."],
        materiality=Materiality.UNKNOWN,
    )
    state = initial_review_state(document, analysis_id="unknown-materiality")
    state["findings"] = {"f_unknown": record_for(finding)}
    decision = evaluate_escalation(state)
    assert decision.required is True
    assert "MATERIAL_UNRESOLVED_AMBIGUITY" in decision.reason_codes


def test_schema_for_repair_and_investigation() -> None:
    assert schema_for_action(RoutingAction.REPAIR_RESPONSE) == "TargetedReviewResponse"
    assert schema_for_action(RoutingAction.INVESTIGATE_TARGETED) == "InvestigationResponse"


@pytest.mark.asyncio
async def test_valid_initial_response_completes_with_one_llm_call(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="one_call",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 1
    assert result["final_report"] is not None
    assert result["final_report"].overall_analysis_status == OverallStatus.COMPLETE
    coverage = result.get("criterion_coverage") or {}
    assert coverage
    assert all(entry.coverage_state.value in {"ASSESSED", "NOT_APPLICABLE"} for entry in coverage.values())


@pytest.mark.asyncio
async def test_large_deficiencies_are_consolidated_into_bounded_followups(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    incomplete = complete_review_payload(omit_rules=["CMP-04", "CMP-05"])
    incomplete["evidence"][0]["exact_quote"] = "this quotation is not in the contract"
    repair = repair_omitted_rules("CMP-04", "CMP-05")
    repair["corrected_findings"] = complete_review_payload()["findings"]
    repair["corrected_criterion_assessments"] = [
        row for group in incomplete["rulebook_assessments"]
        for row in group["criterion_assessments"] if "E1" in row["evidence_refs"]
    ]
    from tests.integration.review_helpers import batch_repair_payloads
    batches = batch_repair_payloads(repair)
    model = FakeReviewModel([assistant_json(incomplete), *[assistant_json(batch) for batch in batches]])
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="consolidated_repair",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 1 + len(batches)
    assert result["run_status"].value == "COMPLETE"
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_open_ended_finding_is_preserved(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    payload = complete_review_payload()
    payload["evidence"].append(
        {
            "local_evidence_ref": "E2",
            "page_number": 1,
            "exact_quote": "Customer shall pay a monthly fee of $1,000.00.",
        }
    )
    payload["open_ended_findings"] = [
        finding_draft(
            local_ref="F-OPEN",
            title="Independent fee observation",
            description="The monthly fee is stated as a recurring charge.",
            finding_type="CLEAR",
            rule_ids=[],
            criterion_ids=[],
            evidence_refs=["E2"],
            severity="NONE",
            materiality="NON_MATERIAL",
            source="OPEN_ENDED",
        )
    ]
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="open_ended",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    report = result["final_report"]
    assert report is not None
    assert any(item.title == "Independent fee observation" for item in report.open_ended_findings)


@pytest.mark.asyncio
async def test_incomplete_coverage_takes_precedence(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    incomplete = complete_review_payload(omit_rules=["CMP-05"])
    model = FakeReviewModel(
        [
            assistant_json(incomplete),
            assistant_json(targeted_repair_payload()),
            assistant_json(targeted_repair_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="incomplete_coverage",
        interactive=False,
        review_model=model,
    )
    report = result["final_report"]
    assert report is not None
    assert report.overall_analysis_status == OverallStatus.INCOMPLETE
    assert report.incomplete_coverage is True


def test_choose_route_records_reason_codes() -> None:
    document = termination_document()
    state = initial_review_state(document, analysis_id="route")
    decision = choose_route(state)
    assert decision.reason_codes


@pytest.mark.asyncio
async def test_shared_evidence_references_resolve_to_one_verified_span(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    payload = complete_review_payload()
    payload["findings"].append(
        finding_draft(
            local_ref="F2",
            title="Parties restated",
            description="The same party quotation supports a second finding.",
            finding_type="CLEAR",
            rule_ids=["GEN-02"],
            criterion_ids=["GEN-02-C01"],
            evidence_refs=["E1"],
            severity="NONE",
            materiality="NON_MATERIAL",
        )
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="shared_evidence",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    first = finding_titled(result, "Contracting parties identified")
    second = finding_titled(result, "Parties restated")
    assert first.evidence and second.evidence
    assert first.evidence[0].exact_quote == second.evidence[0].exact_quote
    assert first.evidence[0].start_offset == second.evidence[0].start_offset
    verified = result.get("verified_evidence") or {}
    assert len(verified) == 1


@pytest.mark.asyncio
async def test_duplicate_evidence_quotations_are_consolidated(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    payload = complete_review_payload()
    payload["evidence"].append(
        {
            "local_evidence_ref": "E2",
            "page_number": 1,
            "section_label": None,
            "exact_quote": PARTY_QUOTE,
        }
    )
    payload["findings"].append(
        finding_draft(
            local_ref="F2",
            title="Duplicate party quotation",
            description="A second local evidence reference cites the same span.",
            finding_type="CLEAR",
            rule_ids=["GEN-02"],
            criterion_ids=["GEN-02-C01"],
            evidence_refs=["E2"],
            severity="NONE",
            materiality="NON_MATERIAL",
        )
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="duplicate_quotes",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    verified = result.get("verified_evidence") or {}
    assert len(verified) == 1
    first = finding_titled(result, "Contracting parties identified")
    second = finding_titled(result, "Duplicate party quotation")
    assert first.evidence[0].start_offset == second.evidence[0].start_offset
    assert first.evidence[0].end_offset == second.evidence[0].end_offset
    assert first.evidence[0].page_number == second.evidence[0].page_number


def test_tool_continuations_cannot_bypass_model_call_budget() -> None:
    document = termination_document()
    state = initial_review_state(document, analysis_id="tool-budget")
    state["autonomous_model_calls"] = 6
    state["pending_tool_calls"] = [
        ToolCall(tool_call_id="call_1", name="lookup_page", arguments={"page_number": 1})
    ]
    decision = choose_route(state)
    assert decision.action == RoutingAction.GENERATE_REPORT
    assert "MODEL_CALL_BUDGET_EXHAUSTED" in decision.reason_codes


@pytest.mark.asyncio
async def test_generic_investigation_does_not_trigger_another_call(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    payload = complete_review_payload()
    payload["unresolved_questions"] = [
        {
            "related_rule_ids": ["RSK-01"],
            "related_criterion_ids": ["RSK-01-C01"],
            "related_finding_references": ["F1"],
            "unresolved_question": "Please review the contract again",
            "reason": "increase confidence",
            "information_required": "A second pass over the same document.",
            "expected_source": "CONTRACT",
            "expected_contribution": "Higher confidence.",
        }
    ]
    model = FakeReviewModel([assistant_json(payload)])
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="generic_investigation",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 1
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_technical_failure_is_not_treated_as_contractual_ambiguity(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="technical_failure",
        interactive=False,
        review_model=FakeReviewModel(error=RuntimeError("provider unavailable")),
    )
    assert result["run_status"].value == "FAILED"
    assert not (result.get("human_review_items") or {})
    report = result.get("final_report")
    assert report is not None
    assert report.overall_analysis_status == OverallStatus.FAILED
    pending = await get_pending_human_review_items("technical_failure", settings=_settings(tmp_path))
    assert pending == []


@pytest.mark.asyncio
async def test_human_acknowledgment_does_not_remove_existing_risk(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    payload = human_ambiguity_payload()
    payload["evidence"].append(
        {
            "local_evidence_ref": "E3",
            "page_number": 1,
            "section_label": None,
            "exact_quote": "Customer shall pay a monthly fee of $1,000.00.",
        }
    )
    payload["findings"].append(
        finding_draft(
            local_ref="F-FEE",
            title="Uncapped late-fee exposure",
            description="The agreement states a monthly fee without a late-payment cap.",
            finding_type="RISK_IDENTIFIED",
            rule_ids=["FIN-01"],
            criterion_ids=["FIN-01-C01"],
            evidence_refs=["E3"],
            severity="HIGH",
            materiality="MATERIAL",
            consequences="Unpaid invoices can accumulate without a stated ceiling.",
        )
    )
    settings = _settings(tmp_path)
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="ack_risk",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    pending = await get_pending_human_review_items("ack_risk", settings=settings)
    item = pending[0]
    final = await resume_review(
        "ack_risk",
        [
            {
                "review_id": item.review_id,
                "decision_type": "ACCEPT_INTERPRETATION",
                "selected_interpretation": item.alternative_interpretations[0],
                "justification": "The commercial team accepted the listed reading.",
                "reviewer": "reviewer-ack",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        review_model=FakeReviewModel([]),
    )
    risk = finding_titled(final, "Uncapped late-fee exposure")
    assert risk.status == FindingStatus.RISK_IDENTIFIED
    assert risk.human_resolution != HumanResolutionStatus.ACCEPTED or risk.status == FindingStatus.RISK_IDENTIFIED
    report = final["final_report"]
    assert report is not None
    assert any(item.title == "Uncapped late-fee exposure" for item in current_findings(final))
    assert report.identified_risk_count >= 1


@pytest.mark.asyncio
async def test_core_analysis_works_without_sqlite_cache(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    cache_path = tmp_path / "validated_analyses.sqlite"
    assert not cache_path.exists()
    result = await start_review(
        pdf_path=pdf_path,
        settings=_settings(tmp_path),
        analysis_id="no_cache",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(complete_review_payload())]),
    )
    assert result["final_report"] is not None
    assert result["final_report"].overall_analysis_status == OverallStatus.COMPLETE
