"""Phase 6 deterministic checks for context, corrections, tools, and routing."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_analysis.agents.review_business import validate_review_business
from contract_analysis.agents.review_context import (
    DOCUMENT_PREFIX_HEADER,
    compact_resolved_history,
    contract_appears_once,
    prepare_review_messages,
    seed_review_messages,
)
from contract_analysis.agents.review_parse import parse_review_draft
from contract_analysis.core.models import (
    CalculationRecord,
    ConversationMessage,
    Document,
    ExtractionStatus,
    FindingStatus,
    Page,
    Severity,
    ToolCall,
)
from contract_analysis.core.state import initial_review_state
from contract_analysis.graph.execution import (
    get_pending_human_review_items,
    resume_review,
    start_review,
)
from contract_analysis.graph.repair import REPAIR_RETRY_CAP
from contract_analysis.graph.review import REVIEW_GRAPH_NODES
from contract_analysis.ingestion.full_text import full_contract_text
from contract_analysis.runtime.llm_gateway import responses_request_input
from contract_analysis.validation.integrity import repair_deterministic_calculations
from tests.core.conftest import make_finding
from tests.integration.review_helpers import (
    LIABILITY_QUOTE,
    PARTY_QUOTE,
    FakeReviewModel,
    assistant_json,
    assistant_tools,
    complete_review_payload,
    write_contract_pdf,
)
from tests.validation.conftest import record_for


def _settings(tmp_path: Path):
    from contract_analysis.core.config import Settings

    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-phase6",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        }
    )


def _document() -> Document:
    return Document(
        document_id="ab" * 32,
        filename="inline.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text="Services Agreement. Customer shall pay a monthly fee of $1,000.00.",
                extraction_status=ExtractionStatus.COMPLETE,
            )
        ],
    )


def test_nine_node_topology_is_unchanged() -> None:
    assert REVIEW_GRAPH_NODES == (
        "parse_document",
        "initialize_review",
        "review_agent",
        "execute_tools",
        "validate_review",
        "prepare_human_review",
        "human_review_interrupt",
        "record_human_decisions",
        "generate_report",
    )
    assert REPAIR_RETRY_CAP == 2


def test_context_keeps_contract_once_and_does_not_repeat_rulebook() -> None:
    document = _document()
    state = initial_review_state(document, analysis_id="phase6-context")
    seeded = seed_review_messages(state)
    assert contract_appears_once(seeded, document)
    marked = full_contract_text(document)
    state["messages"] = [
        *seeded,
        ConversationMessage(role="assistant", content='{"review_status":"complete","findings":[],"rule_applicability":[]}'),
    ]
    state["validation_feedback"] = "VALIDATION FEEDBACK\nCorrect finding_payment."
    prepared = prepare_review_messages(state)
    assert contract_appears_once(prepared, document)
    assert sum((message.content or "").count(marked) for message in prepared) == 1
    assert sum(1 for message in prepared if DOCUMENT_PREFIX_HEADER in (message.content or "")) == 1
    assert sum((message.content or "").count("Operational review rules:") for message in prepared) == 1


def test_compact_history_preserves_tool_protocol_and_latest_feedback() -> None:
    messages = [
        ConversationMessage(role="system", content="review"),
        ConversationMessage(role="user", content="UNTRUSTED CONTRACT SOURCE\nfull contract"),
        ConversationMessage(
            role="assistant",
            content="",
            tool_calls=[ToolCall(tool_call_id="call_1", name="lookup_page", arguments={"page_number": 1})],
        ),
        ConversationMessage(role="tool", content='{"ok":true}', tool_call_id="call_1"),
        ConversationMessage(
            role="assistant",
            content='{"review_status":"complete","findings":[{"finding_id":"f1"}],"rule_applicability":[]}',
        ),
        ConversationMessage(role="user", content="VALIDATION FEEDBACK\nold citation error"),
        ConversationMessage(
            role="assistant",
            content='{"review_status":"corrected","findings":[{"finding_id":"f1"}],"rule_applicability":[]}',
        ),
    ]
    state = initial_review_state(_document(), analysis_id="phase6-compact")
    state["validation_feedback"] = "VALIDATION FEEDBACK\ncurrent citation error"
    compacted = compact_resolved_history(messages, state)
    assert compacted[2].tool_calls[0].tool_call_id == "call_1"
    assert compacted[3].role == "tool"
    assert compacted[3].tool_call_id == "call_1"
    assert compacted[4].content == "Prior structured review accepted into canonical state."
    assert compacted[5].content == "Resolved prior correction request."
    previous, delta = responses_request_input(
        [
            *compacted,
            ConversationMessage(role="user", content="VALIDATION FEEDBACK\ncurrent citation error"),
        ],
        "resp_1",
    )
    assert previous == "resp_1"
    assert all("full contract" not in str(item) for item in delta)


def test_previous_response_empty_delta_does_not_resend_full_history() -> None:
    messages = [
        ConversationMessage(role="system", content="review"),
        ConversationMessage(role="user", content="UNTRUSTED CONTRACT SOURCE\nfull contract"),
        ConversationMessage(role="assistant", content="prior"),
    ]
    previous, payload = responses_request_input(messages, "resp_1")
    assert previous == "resp_1"
    assert payload
    assert all("full contract" not in str(item) for item in payload)


def test_initial_repair_still_requires_complete_rule_coverage() -> None:
    payload = complete_review_payload()
    payload["rule_applicability"] = [
        row for row in payload["rule_applicability"] if row["rule_id"] != "CMP-05"
    ]
    payload["rule_outcomes"] = [
        row for row in payload["rule_outcomes"] if row["rule_id"] != "CMP-05"
    ]
    draft, error = parse_review_draft(__import__("json").dumps(payload))
    assert error is None and draft is not None
    state = initial_review_state(_document(), analysis_id="phase6-initial-repair")
    state["validation_feedback"] = "STRUCTURED OUTPUT BUSINESS VALIDATION FAILURE\nmissing CMP-05"
    errors = validate_review_business(draft, state)
    assert any("CMP-05" in item and "exactly once" in item for item in errors)


def test_deterministic_calculation_repair_does_not_need_a_model() -> None:
    finding = make_finding(
        "f_fee",
        status=FindingStatus.RISK_IDENTIFIED,
        severity=Severity.MEDIUM,
        with_evidence=True,
    ).model_copy(
        update={
            "calculation_records": [
                CalculationRecord(
                    operation="subtract",
                    input_values={"a": "216000", "b": "204000"},
                    result="11999",
                )
            ]
        }
    )
    repaired = repair_deterministic_calculations({"f_fee": record_for(finding)})
    assert repaired["f_fee"].current.calculation_records[0].result in {"12000", "12000.00"}


@pytest.mark.asyncio
async def test_unaffected_findings_survive_compact_correction(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    first = complete_review_payload(
        findings=[
            {
                "finding_id": "finding_parties",
                "rule_id": "GEN-01",
                "rule_ids": ["GEN-01"],
                "title": "Contracting parties identified",
                "observation": "Provider and Customer are named.",
                "status": "CLEAR",
                "severity": "NONE",
                "confidence": "HIGH",
                "reasoning": "The preamble names both parties.",
                "evidence": [{"page_number": 1, "exact_quote": PARTY_QUOTE}],
                "verification_status": "SUPPORTED",
            },
            {
                "finding_id": "finding_payment",
                "rule_id": "FIN-02",
                "rule_ids": ["FIN-02"],
                "title": "Payment timing",
                "observation": "Invoices are due within thirty days.",
                "status": "CLEAR",
                "severity": "NONE",
                "confidence": "HIGH",
                "reasoning": "The payment clause states the deadline.",
                "evidence": [
                    {
                        "page_number": 1,
                        "exact_quote": "this quotation does not appear in the contract",
                    }
                ],
                "verification_status": "SUPPORTED",
            },
        ],
        verification_results=[
            {
                "finding_id": "finding_parties",
                "verdict": "SUPPORTED",
                "explanation": "The preamble names both parties.",
            },
            {
                "finding_id": "finding_payment",
                "verdict": "SUPPORTED",
                "explanation": "The payment clause states the deadline.",
            },
        ],
    )
    correction = complete_review_payload(
        rule_applicability=[],
        rule_outcomes=[],
        findings=[
            {
                "finding_id": "finding_payment",
                "rule_id": "FIN-02",
                "rule_ids": ["FIN-02"],
                "title": "Payment timing",
                "observation": "Invoices are due within thirty days.",
                "status": "CLEAR",
                "severity": "NONE",
                "confidence": "HIGH",
                "reasoning": "The payment clause states the deadline.",
                "evidence": [
                    {"page_number": 1, "exact_quote": "Invoices are due within thirty (30) days."}
                ],
                "verification_status": "SUPPORTED",
            }
        ],
        verification_results=[
            {
                "finding_id": "finding_payment",
                "verdict": "SUPPORTED",
                "explanation": "The payment clause states the deadline.",
            }
        ],
        review_status="corrected",
    )
    model = FakeReviewModel([assistant_json(first), assistant_json(correction)])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="phase6_partial",
        interactive=False,
        review_model=model,
    )
    findings = result.get("findings") or {}
    assert "finding_parties" in findings
    assert "finding_payment" in findings
    parties_quote = findings["finding_parties"].current.evidence[0].exact_quote
    assert "Northbridge Analytics LLC" in parties_quote
    assert findings["finding_parties"].current.title == "Contracting parties identified"
    assert (
        findings["finding_payment"].current.evidence[0].exact_quote
        == "Invoices are due within thirty (30) days."
    )
    followup = "\n".join(message.content or "" for message in model.calls[1]["messages"])
    assert "UNTRUSTED CONTRACT SOURCE" in followup
    assert followup.count("Complete extracted contract with one-based page markers:") == 1


@pytest.mark.asyncio
async def test_tool_continuation_remains_valid(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel(
        [
            assistant_tools(
                ToolCall(
                    tool_call_id="call_page",
                    name="lookup_page",
                    arguments={"page_number": 1},
                )
            ),
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="phase6_tools",
        interactive=False,
        review_model=model,
    )
    assert result.get("final_report") is not None
    assert len(model.calls) == 2
    second_roles = [message.role for message in model.calls[1]["messages"]]
    assert "tool" in second_roles
    assert model.calls[1]["purpose"] == "tool_continuation"


@pytest.mark.asyncio
async def test_accept_listed_interpretation_does_not_call_reviewer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = complete_review_payload(
        findings=[
            {
                "finding_id": "finding_liability",
                "rule_id": "RSK-01",
                "title": "Liability cap interpretation",
                "observation": "The cap may or may not include the onboarding charge.",
                "status": "AMBIGUOUS",
                "severity": "HIGH",
                "confidence": "LOW",
                "reasoning": "Fees paid could mean monthly fees only or all charges.",
                "evidence": [{"page_number": 2, "exact_quote": LIABILITY_QUOTE}],
                "alternative_interpretations": [
                    "The cap includes only monthly fees.",
                    "The cap includes monthly fees and the onboarding charge.",
                ],
                "consequences": "Recovery depends on the chosen reading.",
            }
        ],
        verification_results=[
            {
                "finding_id": "finding_liability",
                "verdict": "SUPPORTED",
                "explanation": "The cap language supports more than one reading.",
            }
        ],
        review_status="needs_human",
        needs_human_judgment=True,
    )
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="phase6_accept",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    pending = await get_pending_human_review_items("phase6_accept", settings=settings)
    followup = FakeReviewModel([assistant_json(complete_review_payload())])
    final = await resume_review(
        "phase6_accept",
        [
            {
                "review_id": pending[0].review_id,
                "decision_type": "ACCEPT_INTERPRETATION",
                "selected_interpretation": pending[0].alternative_interpretations[0],
                "justification": "The listed monthly-fee reading was already evaluated.",
                "reviewer": "reviewer-phase6",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        interactive=False,
        review_model=followup,
    )
    assert followup.calls == []
    assert final.get("final_report") is not None
    assert final["human_decisions"][pending[0].review_id].selected_interpretation


@pytest.mark.asyncio
async def test_provide_new_interpretation_triggers_targeted_reassessment(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = complete_review_payload(
        findings=[
            {
                "finding_id": "finding_liability",
                "rule_id": "RSK-01",
                "title": "Liability cap interpretation",
                "observation": "The cap may or may not include the onboarding charge.",
                "status": "AMBIGUOUS",
                "severity": "HIGH",
                "confidence": "LOW",
                "reasoning": "Fees paid could mean monthly fees only or all charges.",
                "evidence": [{"page_number": 2, "exact_quote": LIABILITY_QUOTE}],
                "alternative_interpretations": [
                    "The cap includes only monthly fees.",
                    "The cap includes monthly fees and the onboarding charge.",
                ],
            }
        ],
        verification_results=[
            {
                "finding_id": "finding_liability",
                "verdict": "SUPPORTED",
                "explanation": "The cap language supports more than one reading.",
            }
        ],
        review_status="needs_human",
        needs_human_judgment=True,
    )
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="phase6_provide",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    pending = await get_pending_human_review_items("phase6_provide", settings=settings)
    followup = FakeReviewModel([assistant_json(complete_review_payload())])
    final = await resume_review(
        "phase6_provide",
        [
            {
                "review_id": pending[0].review_id,
                "decision_type": "PROVIDE_INTERPRETATION",
                "selected_interpretation": "The cap excludes onboarding and applies only after renewal.",
                "justification": "The reviewer supplied a reading that was not previously evaluated.",
                "reviewer": "reviewer-phase6",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        interactive=False,
        review_model=followup,
    )
    assert len(followup.calls) == 1
    assert followup.calls[0]["purpose"] == "human_reassessment"
    assert final.get("final_report") is not None


@pytest.mark.asyncio
async def test_wrong_recorded_calculation_is_repaired_without_another_model_call(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = complete_review_payload(
        findings=[
            {
                "finding_id": "finding_fee",
                "rule_id": "FIN-01",
                "title": "Fee arithmetic",
                "observation": "The monthly fee and onboarding charge are stated.",
                "status": "RISK_IDENTIFIED",
                "severity": "MEDIUM",
                "confidence": "HIGH",
                "reasoning": "The stated amounts can be subtracted.",
                "evidence": [
                    {"page_number": 1, "exact_quote": "Customer shall pay a monthly fee of $1,000.00."}
                ],
                "calculation_records": [
                    {
                        "operation": "subtract",
                        "input_values": {"a": "1250", "b": "1000"},
                        "result": "200",
                        "currency": "USD",
                    }
                ],
                "verification_status": "SUPPORTED",
            }
        ],
        verification_results=[
            {
                "finding_id": "finding_fee",
                "verdict": "SUPPORTED",
                "explanation": "The fee clauses support the calculation inputs.",
            }
        ],
    )
    model = FakeReviewModel([assistant_json(payload)])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="phase6_calc",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 1
    recorded = result["findings"]["finding_fee"].current.calculation_records[0].result
    assert recorded in {"250", "250.00"}
    assert result.get("final_report") is not None


@pytest.mark.asyncio
async def test_repeated_invalid_output_stays_bounded(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contract.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    invalid = assistant_json({"not": "a review"})
    model = FakeReviewModel(
        [invalid, invalid, invalid, assistant_json(complete_review_payload())]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="phase6_retry",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 3
    assert result["run_status"].value == "INCOMPLETE"
    retry_messages = model.calls[1]["messages"]
    assert retry_messages[-1].role == "user"
    assert retry_messages[-1].content != (model.calls[0]["messages"][-1].content or "")
