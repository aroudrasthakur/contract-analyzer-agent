"""Required architecture-v2 integration cases with mocked model responses."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from contract_analysis.core.config import ExecutionLimits, Settings
from contract_analysis.core.models import (
    AnalysisRunStatus,
    ExtractionStatus,
    FindingStatus,
    OverallStatus,
    ToolCall,
)
from contract_analysis.graph.execution import (
    get_pending_human_review_items,
    get_review_metrics,
    get_review_state,
    is_review_interrupted,
    resume_review,
    start_review,
)
from contract_analysis.graph.review import REVIEW_GRAPH_NODES, compile_review_graph
from contract_analysis.ingestion.parse_pdf import parse_pdf
from contract_analysis.reporting.report import build_report_view
from contract_analysis.rules.loader import load_general_rules
from contract_analysis.rules.registry import ALL_GENERAL_RULE_IDS
from contract_analysis.runtime.checkpoints import review_checkpoint_path
from contract_analysis.tools.calculator import Calculator
from tests.integration.review_helpers import (
    LIABILITY_QUOTE,
    FakeReviewModel,
    assistant_json,
    assistant_tools,
    complete_review_payload,
    finding_draft,
    finding_titled,
    human_ambiguity_payload,
    investigation_payload,
    repair_omitted_rules,
    targeted_repair_payload,
    write_contract_pdf,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _settings(tmp_path: Path, **overrides) -> Settings:
    env = {
        "OPENAI_API_KEY": "sk-test-review-graph",
        "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
        "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
        "CONTRACT_ANALYSIS_MODEL": overrides.pop("model", "gpt-4.1-mini"),
        "LANGSMITH_TRACING": "false",
    }
    limits = ExecutionLimits(
        langgraph_recursion_limit=overrides.pop("langgraph_recursion_limit", 50)
    )
    return Settings.from_env(env, limits=limits)


def _write_pages(path: Path, *pages: str) -> None:
    write_contract_pdf(path, *pages)


def _finding_quotes(result: dict) -> str:
    parts: list[str] = []
    for record in (result.get("findings") or {}).values():
        finding = record.current
        for ev in [*finding.evidence, *finding.related_evidence, *finding.conflicting_evidence]:
            parts.append(ev.exact_quote)
    return " ".join(parts)


TERMINATION_PAGE_1 = (
    "SERVICES AGREEMENT\n"
    "This Services Agreement is entered into by Northbridge Analytics LLC "
    '("Provider") and Helio Retail Inc. ("Customer").\n'
    "Section 4.1 Either party may terminate this Agreement upon thirty (30) days "
    "written notice for convenience."
)
TERMINATION_PAGE_2 = (
    "Section 9.2 Either party may terminate this Agreement upon ninety (90) days "
    "written notice for the same convenience termination event."
)
DISTINCT_NOTICE_PAGE = (
    "SERVICES AGREEMENT\n"
    "This Services Agreement is entered into by Northbridge Analytics LLC "
    '("Provider") and Helio Retail Inc. ("Customer").\n'
    "Section 4.1 Either party may terminate this Agreement for convenience upon "
    "thirty (30) days written notice.\n"
    "Section 9.2 A party may terminate for material breach if the breach remains "
    "uncured for ninety (90) days after written notice."
)
FINANCIAL_PAGE = (
    "SERVICES AGREEMENT\n"
    "This Services Agreement is entered into by Northbridge Analytics LLC "
    '("Provider") and Helio Retail Inc. ("Customer").\n'
    "Section 3. Fees. Customer shall pay $12,000 per month for 24 months. "
    "The stated total contract value is $300,000. "
    "A separate implementation fee of $18,000 is due on the Effective Date."
)
LIABILITY_PAGE_1 = (
    "SERVICES AGREEMENT\n"
    "This Services Agreement is entered into by Northbridge Analytics LLC "
    '("Provider") and Helio Retail Inc. ("Customer").'
)
LIABILITY_PAGE_2 = (
    "Section 8. Liability. Provider's aggregate liability shall not exceed $100,000.\n"
    "Section 9. Exception. The limitation in Section 8 does not apply to "
    "Provider's fraud, willful misconduct, or infringement of third-party rights."
)
SCHEDULE_PAGE = (
    "SERVICES AGREEMENT\n"
    "This Services Agreement is entered into by Northbridge Analytics LLC "
    '("Provider") and Helio Retail Inc. ("Customer").\n'
    "Section 12. Pricing. Fees are set out in Schedule B. Schedule B is not attached "
    "to this copy of the Agreement."
)
UNREADABLE_PAGE_1 = (
    "SERVICES AGREEMENT\n"
    "This Services Agreement is entered into by Northbridge Analytics LLC "
    '("Provider") and Helio Retail Inc. ("Customer").\n'
    "Section 5. Data protection obligations are described on the following page."
)


@pytest.mark.asyncio
async def test_clean_contract_complete_coverage_without_human_review(tmp_path: Path) -> None:
    pdf_path = tmp_path / "clean.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_clean",
        interactive=False,
        review_model=model,
    )
    report = result["final_report"]
    assert report is not None
    assert result["run_status"] == AnalysisRunStatus.COMPLETE
    assert report.overall_analysis_status == OverallStatus.COMPLETE
    assert set(result["rule_applicability"]) == set(ALL_GENERAL_RULE_IDS)
    assert set(result["rule_outcomes"]) == set(ALL_GENERAL_RULE_IDS)
    assert not result.get("human_review_items")
    assert not await is_review_interrupted("case_clean", settings=settings)
    finding = finding_titled(result, "Contracting parties identified")
    assert finding.evidence[0].chunk_id == ""
    assert finding.verification_status.value == "SUPPORTED"
    assert finding.evidence[0].citation_match.value in {"EXACT", "UNCHECKED"}
    assert len(load_general_rules()) == 27
    nodes = set(compile_review_graph().get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == set(REVIEW_GRAPH_NODES)


@pytest.mark.asyncio
async def test_termination_contradiction_escalates_with_both_passages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "contradiction.pdf"
    _write_pages(pdf_path, TERMINATION_PAGE_1, TERMINATION_PAGE_2)
    settings = _settings(tmp_path)
    payload = complete_review_payload()
    payload["evidence"].extend(
        [
            {
                "local_evidence_ref": "E2",
                "page_number": 1,
                "exact_quote": "thirty (30) days written notice for convenience",
            },
            {
                "local_evidence_ref": "E3",
                "page_number": 2,
                "exact_quote": "ninety (90) days written notice for the same convenience termination event",
            },
        ]
    )
    payload["findings"] = [
        finding_draft(
            local_ref="F-NOTICE",
            title="Conflicting convenience termination notice periods",
            description="Sections 4.1 and 9.2 state different notice periods for the same trigger.",
            finding_type="AMBIGUOUS",
            rule_ids=["LIF-01"],
            criterion_ids=["LIF-01-C01"],
            evidence_refs=["E2"],
            conflicting_evidence_refs=["E3"],
            severity="HIGH",
            interpretations=[
                "Section 4.1's 30-day convenience notice controls.",
                "Section 9.2's 90-day convenience notice controls.",
            ],
            consequences="Exit timing depends on which notice period is applied.",
        )
    ]
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_contradiction",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    assert result.get("final_report") is None
    pending = await get_pending_human_review_items("case_contradiction", settings=settings)
    assert pending
    quotes = " ".join(ev.exact_quote for ev in pending[0].evidence)
    finding_quotes = _finding_quotes(result)
    combined = quotes + " " + finding_quotes
    assert "thirty (30) days" in combined
    assert "ninety (90) days" in combined
    question = pending[0].recommended_action or pending[0].title
    assert "30" in question or "notice" in question.lower() or pending[0].evidence


@pytest.mark.asyncio
async def test_distinct_notice_periods_are_not_automatic_contradictions(tmp_path: Path) -> None:
    pdf_path = tmp_path / "distinct.pdf"
    _write_pages(pdf_path, DISTINCT_NOTICE_PAGE)
    settings = _settings(tmp_path)
    payload = complete_review_payload()
    payload["evidence"].extend(
        [
            {
                "local_evidence_ref": "E2",
                "page_number": 1,
                "exact_quote": "terminate this Agreement for convenience upon thirty (30) days written notice",
            },
            {
                "local_evidence_ref": "E3",
                "page_number": 1,
                "exact_quote": "terminate for material breach if the breach remains uncured for ninety (90) days after written notice",
            },
        ]
    )
    payload["findings"] = [
        finding_draft(
            local_ref="F-CONV",
            title="Convenience termination notice is 30 days",
            description="Convenience termination requires thirty days' notice.",
            finding_type="CLEAR",
            rule_ids=["LIF-01"],
            criterion_ids=["LIF-01-C01"],
            evidence_refs=["E2"],
            severity="NONE",
            materiality="NON_MATERIAL",
        ),
        finding_draft(
            local_ref="F-CURE",
            title="Material-breach cure period is 90 days",
            description="Material breach may be terminated after a ninety-day cure period.",
            finding_type="CLEAR",
            rule_ids=["LIF-02"],
            criterion_ids=["LIF-02-C01"],
            evidence_refs=["E3"],
            severity="NONE",
            materiality="NON_MATERIAL",
        ),
    ]
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_distinct_notice",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    report = result["final_report"]
    assert report is not None
    statuses = {record.current.status for record in result["findings"].values()}
    assert FindingStatus.AMBIGUOUS not in statuses
    observations = " ".join(record.current.observation.lower() for record in result["findings"].values())
    assert "contradict" not in observations
    assert report.overall_analysis_status == OverallStatus.COMPLETE


@pytest.mark.asyncio
async def test_financial_discrepancy_keeps_implementation_fee_separate(tmp_path: Path) -> None:
    pdf_path = tmp_path / "financial.pdf"
    _write_pages(pdf_path, FINANCIAL_PAGE)
    settings = _settings(tmp_path)
    calc = Calculator()
    recurring = calc.compute("recurring_total", {"amount": "12000", "periods": "24"})
    difference = calc.compute("subtract", {"a": "300000", "b": recurring.result})
    assert recurring.result == "288000.00"
    assert difference.result == "12000.00"
    payload = complete_review_payload()
    payload["evidence"].extend(
        [
            {
                "local_evidence_ref": "E2",
                "page_number": 1,
                "exact_quote": "Customer shall pay $12,000 per month for 24 months.",
            },
            {
                "local_evidence_ref": "E3",
                "page_number": 1,
                "exact_quote": "The stated total contract value is $300,000.",
            },
            {
                "local_evidence_ref": "E4",
                "page_number": 1,
                "exact_quote": "A separate implementation fee of $18,000 is due on the Effective Date.",
            },
        ]
    )
    payload["findings"] = [
        finding_draft(
            local_ref="F-FEE",
            title="Stated total does not match recurring fees",
            description=(
                "Monthly fees of $12,000 for 24 months equal $288,000, while the "
                "contract states $300,000, a difference of $12,000."
            ),
            finding_type="RISK_IDENTIFIED",
            rule_ids=["FIN-01"],
            criterion_ids=["FIN-01-C01"],
            evidence_refs=["E2", "E3"],
            related_evidence_refs=["E4"],
            severity="HIGH",
            calculation_records=[
                {
                    "operation": "recurring_total",
                    "input_values": {"amount": "12000", "periods": "24"},
                    "result": "288000.00",
                    "currency": "USD",
                },
                {
                    "operation": "subtract",
                    "input_values": {"a": "300000", "b": "288000.00"},
                    "result": "12000.00",
                    "currency": "USD",
                },
            ],
        )
    ]
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_financial",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    finding = finding_titled(result, "Stated total does not match recurring fees")
    assert "$288,000" in finding.observation
    assert "$300,000" in finding.observation
    assert "$12,000" in finding.observation
    related = " ".join(ev.exact_quote for ev in finding.related_evidence)
    assert "$18,000" in related
    assert "$18,000" not in finding.observation or "separate" in finding.observation.lower()
    assert finding.calculation_records[0].result == "288000.00"


@pytest.mark.asyncio
async def test_liability_exception_reassesses_universal_cap(tmp_path: Path) -> None:
    pdf_path = tmp_path / "liability.pdf"
    _write_pages(pdf_path, LIABILITY_PAGE_1, LIABILITY_PAGE_2)
    settings = _settings(tmp_path)
    first = complete_review_payload()
    first["evidence"].append(
        {
            "local_evidence_ref": "E2",
            "page_number": 2,
            "exact_quote": "Provider's aggregate liability shall not exceed $100,000.",
        }
    )
    first["findings"] = [
        finding_draft(
            local_ref="F-CAP",
            title="Universal liability cap",
            description="Provider liability is capped at $100,000 in all cases.",
            finding_type="RISK_IDENTIFIED",
            rule_ids=["RSK-01"],
            criterion_ids=["RSK-01-C01"],
            evidence_refs=["E2"],
            severity="HIGH",
        )
    ]
    first["unresolved_questions"] = [
        {
            "related_rule_ids": ["RSK-01"],
            "related_criterion_ids": ["RSK-01-C01"],
            "related_finding_references": ["F-CAP"],
            "unresolved_question": "Does Section 9 create exceptions to the Section 8 liability cap?",
            "reason": "The first assessment treated the cap as universal without examining the exception clause.",
            "information_required": "The text of Section 9 and its relationship to Section 8.",
            "expected_source": "CONTRACT",
            "expected_contribution": "Determine whether the cap is qualified by identified exceptions.",
        }
    ]
    second = investigation_payload(
        investigation_question_id="Q-CAP",
        supported_interpretation="Section 9 qualifies the Section 8 cap.",
        evidence=[
            {
                "local_evidence_ref": "E2",
                "page_number": 2,
                "exact_quote": "Provider's aggregate liability shall not exceed $100,000.",
            },
            {
                "local_evidence_ref": "E3",
                "page_number": 2,
                "exact_quote": (
                    "The limitation in Section 8 does not apply to Provider's fraud, "
                    "willful misconduct, or infringement of third-party rights."
                ),
            },
        ],
        affected_findings=[
            finding_draft(
                local_ref="F-CAP",
                title="Liability cap with identified exceptions",
                description=(
                    "Provider liability is capped at $100,000 except for fraud, "
                    "willful misconduct, or third-party infringement."
                ),
                finding_type="RISK_IDENTIFIED",
                rule_ids=["RSK-01"],
                criterion_ids=["RSK-01-C01"],
                evidence_refs=["E2"],
                related_evidence_refs=["E3"],
                severity="MEDIUM",
            )
        ],
    )
    model = FakeReviewModel([assistant_json(first), assistant_json(second)])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_liability",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 2
    finding = finding_titled(result, "Liability cap with identified exceptions")
    assert "except" in finding.observation.lower() or "exception" in finding.title.lower()
    related = " ".join(ev.exact_quote for ev in finding.related_evidence)
    assert "does not apply" in related
    assert "in all cases" not in finding.observation.lower()


@pytest.mark.asyncio
async def test_incorrect_citation_is_corrected_by_same_reviewer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "citation.pdf"
    _write_pages(pdf_path, FINANCIAL_PAGE)
    settings = _settings(tmp_path)
    bad = complete_review_payload()
    bad["evidence"].append(
        {
            "local_evidence_ref": "E2",
            "page_number": 2,
            "exact_quote": "Customer shall pay $15,000 per month for 24 months.",
        }
    )
    bad["findings"] = [
        finding_draft(
            local_ref="F-FEE",
            title="Monthly fee",
            description="The monthly fee is $15,000.",
            finding_type="CLEAR",
            rule_ids=["FIN-01"],
            criterion_ids=["FIN-01-C01"],
            evidence_refs=["E2"],
            severity="NONE",
            materiality="NON_MATERIAL",
        )
    ]
    good = targeted_repair_payload(
        corrected_findings=[
            finding_draft(
                local_ref="F-FEE",
                title="Monthly fee",
                description="The monthly fee is $12,000.",
                finding_type="CLEAR",
                rule_ids=["FIN-01"],
                criterion_ids=["FIN-01-C01"],
                evidence_refs=["E2"],
                severity="NONE",
                materiality="NON_MATERIAL",
            )
        ],
        evidence=[
            {
                "local_evidence_ref": "E2",
                "page_number": 1,
                "exact_quote": "Customer shall pay $12,000 per month for 24 months.",
            }
        ],
    )
    model = FakeReviewModel([assistant_json(bad), assistant_json(good)])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_citation",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 2
    finding = finding_titled(result, "Monthly fee")
    assert finding.evidence[0].page_number == 1
    assert "$12,000" in finding.evidence[0].exact_quote
    assert "$15,000" not in finding.evidence[0].exact_quote


@pytest.mark.asyncio
async def test_missing_schedule_b_is_qualified(tmp_path: Path) -> None:
    pdf_path = tmp_path / "schedule.pdf"
    _write_pages(pdf_path, SCHEDULE_PAGE)
    settings = _settings(tmp_path)
    payload = complete_review_payload()
    payload["evidence"].append(
        {
            "local_evidence_ref": "E2",
            "page_number": 1,
            "exact_quote": "Schedule B is not attached to this copy of the Agreement.",
        }
    )
    payload["findings"] = [
        finding_draft(
            local_ref="F-SCHED",
            title="Schedule B is not attached to the supplied copy",
            description=(
                "The supplied PDF refers to Schedule B and states that Schedule B "
                "is not attached. Pricing in Schedule B cannot be reviewed from this copy."
            ),
            finding_type="MISSING",
            rule_ids=["CMP-01"],
            criterion_ids=["CMP-01-C01"],
            evidence_refs=["E2"],
            severity="LOW",
            missing=["A copy of Schedule B from the supplied contractual package."],
        )
    ]
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_schedule",
        interactive=False,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    finding = finding_titled(result, "Schedule B is not attached to the supplied copy")
    assert finding.status == FindingStatus.MISSING
    assert "supplied" in finding.observation.lower()
    assert finding.missing_information


@pytest.mark.asyncio
async def test_unreadable_page_qualifies_missing_provision_claims(tmp_path: Path) -> None:
    pdf_path = tmp_path / "unreadable.pdf"
    _write_pages(pdf_path, UNREADABLE_PAGE_1, "")
    document = parse_pdf(pdf_path)
    assert document.pages[1].extraction_status == ExtractionStatus.UNREADABLE
    settings = _settings(tmp_path)
    unqualified = complete_review_payload()
    unqualified["evidence"].append(
        {
            "local_evidence_ref": "E2",
            "page_number": 1,
            "exact_quote": "Data protection obligations are described on the following page.",
        }
    )
    unqualified["findings"] = [
        finding_draft(
            local_ref="F-DPA",
            title="Data protection clause is absent",
            description="The contract contains no data protection provision.",
            finding_type="MISSING",
            rule_ids=["CMP-02"],
            criterion_ids=["CMP-02-C01"],
            evidence_refs=["E2"],
            severity="HIGH",
            missing=["The data protection clause referenced on page 2."],
        )
    ]
    unqualified["unresolved_questions"] = [
        {
            "related_rule_ids": ["CMP-02"],
            "related_criterion_ids": ["CMP-02-C01"],
            "related_finding_references": ["F-DPA"],
            "unresolved_question": "Can the data protection clause referenced on page 1 be confirmed from extractable text?",
            "reason": "Page 2 is unreadable, so absence is not definitive.",
            "information_required": "Readable text of page 2 or a qualified absence claim.",
            "expected_source": "CONTRACT",
            "expected_contribution": "Qualify the missing-provision claim to the supplied extractable pages.",
        }
    ]
    qualified = investigation_payload(
        investigation_question_id="Q-DPA",
        remaining_uncertainty="Page 2 is unreadable.",
        missing_external_information="A readable copy of page 2.",
        evidence=[
            {
                "local_evidence_ref": "E2",
                "page_number": 1,
                "exact_quote": "Data protection obligations are described on the following page.",
            }
        ],
        affected_findings=[
            finding_draft(
                local_ref="F-DPA",
                title="Data protection clause cannot be confirmed",
                description=(
                    "Page 2 is unreadable. The data protection clause referenced on page 1 "
                    "cannot be confirmed from extractable pages of the supplied PDF."
                ),
                finding_type="UNVERIFIED",
                rule_ids=["CMP-02"],
                criterion_ids=["CMP-02-C01"],
                evidence_refs=["E2"],
                severity="HIGH",
                missing=["A readable copy of page 2 or confirmation of the data protection terms."],
            )
        ],
    )
    model = FakeReviewModel([assistant_json(unqualified), assistant_json(qualified)])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_unreadable",
        interactive=True,
        review_model=model,
    )
    assert len(model.calls) >= 2
    finding = next(
        record.current
        for record in result["findings"].values()
        if "data protection" in record.current.title.lower()
        or "unreadable" in record.current.observation.lower()
    )
    assert finding.status in {FindingStatus.UNVERIFIED, FindingStatus.AMBIGUOUS, FindingStatus.MISSING}
    text = (finding.observation + " " + finding.reasoning).lower()
    assert "unreadable" in text or "extractable" in text or "supplied" in text
    pending = await get_pending_human_review_items("case_unreadable", settings=settings)
    if pending:
        action = (pending[0].recommended_action or pending[0].title or "").lower()
        assert "readable" in action or "unresolved" in action or pending[0].evidence


@pytest.mark.asyncio
async def test_tool_cycle_returns_to_same_reviewer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "tools.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    model = FakeReviewModel(
        [
            assistant_tools(
                ToolCall(
                    tool_call_id="call_calc",
                    name="calculate",
                    arguments={
                        "operation": "recurring_total",
                        "operands": {"amount": "1000", "periods": "12"},
                    },
                )
            ),
            assistant_json(complete_review_payload()),
        ]
    )
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_tools",
        interactive=False,
        review_model=model,
    )
    assert len(model.calls) == 2
    assert result["tool_results"]["call_calc"].ok is True
    assert result.get("final_report") is not None
    stored = await get_review_state("case_tools", settings=settings)
    assert stored is not None
    assert stored["execution_metrics"].tool_calls >= 1
    assert stored["execution_metrics"].review_iterations >= 2


@pytest.mark.asyncio
async def test_human_interrupt_checkpoint_and_process_exit_resume(tmp_path: Path) -> None:
    pdf_path = tmp_path / "human.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = human_ambiguity_payload()
    paused = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_human_exit",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    assert paused.get("final_report") is None
    assert await is_review_interrupted("case_human_exit", settings=settings)
    pending = await get_pending_human_review_items("case_human_exit", settings=settings)
    assert pending
    assert pending[0].evidence
    original_quote = pending[0].evidence[0].exact_quote
    checkpoint = review_checkpoint_path(settings.contract_analysis_db_path)
    assert checkpoint.exists()
    metrics_before = await get_review_metrics("case_human_exit", settings=settings)
    context_before = dict((await get_review_state("case_human_exit", settings=settings) or {}).get("observability_context") or {})

    decision = {
        "review_id": pending[0].review_id,
        "decision_type": "LEAVE_UNRESOLVED",
        "selected_interpretation": None,
        "justification": "Need commercial input before choosing a reading.",
        "reviewer": "reviewer-exit",
        "timestamp": "2026-12-18T00:00:00+00:00",
    }
    followup = complete_review_payload()
    script = f"""
import asyncio, json, os, sys
from pathlib import Path
sys.path.insert(0, {str(REPO_ROOT)!r})
from contract_analysis.core.config import Settings
from contract_analysis.graph.execution import resume_review
from tests.integration.review_helpers import FakeReviewModel, assistant_json

settings = Settings.from_env({{
    "OPENAI_API_KEY": "sk-test-review-graph",
    "CONTRACT_ANALYSIS_DB_PATH": {str(settings.contract_analysis_db_path)!r},
    "CONTRACT_ANALYSIS_LOG_PATH": {str(settings.contract_analysis_log_path)!r},
    "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
    "LANGSMITH_TRACING": "false",
}})
decision = json.loads({json.dumps(decision)!r})
followup = json.loads({json.dumps(followup)!r})
result = asyncio.run(resume_review(
    "case_human_exit",
    [decision],
    settings=settings,
    interactive=False,
    review_model=FakeReviewModel([assistant_json(followup)]),
))
report = result.get("final_report")
print(json.dumps({{
    "has_report": report is not None,
    "decision_count": len(result.get("human_decisions") or {{}}),
    "finding_ids": sorted((result.get("findings") or {{}}).keys()),
    "quote": next(iter((result.get("findings") or {{}}).values())).current.evidence[0].exact_quote if result.get("findings") else "",
    "metrics": (result.get("execution_metrics").model_dump(mode="json") if result.get("execution_metrics") is not None else {{}}),
    "trace_ids": (result.get("observability_context") or {{}}).get("trace_ids"),
    "continuation": (result.get("observability_context") or {{}}).get("continuation_of_trace_id"),
}}))
"""
    env = os.environ.copy()
    env["OPENAI_API_KEY"] = "sk-test-review-graph"
    env["LANGSMITH_TRACING"] = "false"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    payload_out = json.loads(completed.stdout.strip().splitlines()[-1])
    assert payload_out["has_report"] is True
    assert payload_out["decision_count"] >= 1
    stored = await get_review_state("case_human_exit", settings=settings)
    assert stored is not None
    assert stored.get("human_decisions")
    decision_obj = next(iter(stored["human_decisions"].values()))
    finding = finding_titled(stored, "Liability cap interpretation")
    assert finding.evidence[0].exact_quote == original_quote
    assert decision_obj.justification != finding.evidence[0].exact_quote
    metrics_after = await get_review_metrics("case_human_exit", settings=settings)
    assert metrics_after["execution_metrics"]
    assert metrics_before["execution_metrics"]
    context_after = dict(stored.get("observability_context") or {})
    if context_before.get("root_trace_id"):
        assert context_after.get("root_trace_id") == context_before.get("root_trace_id") or context_after.get(
            "continuation_of_trace_id"
        )


@pytest.mark.asyncio
async def test_leave_unresolved_preserves_issue_without_repeat_approval(tmp_path: Path) -> None:
    pdf_path = tmp_path / "leave.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    payload = human_ambiguity_payload()
    await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_leave",
        interactive=True,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    pending = await get_pending_human_review_items("case_leave", settings=settings)
    followup = FakeReviewModel([assistant_json(complete_review_payload())])
    final = await resume_review(
        "case_leave",
        [
            {
                "review_id": pending[0].review_id,
                "decision_type": "LEAVE_UNRESOLVED",
                "justification": "Leave the competing readings open.",
                "reviewer": "reviewer-leave",
                "timestamp": "2026-12-18T00:00:00+00:00",
            }
        ],
        settings=settings,
        interactive=False,
        review_model=followup,
    )
    report = final["final_report"]
    assert report is not None
    assert report.human_decisions
    assert report.human_decisions[0].decision_type.value == "LEAVE_UNRESOLVED"
    unresolved_titles = {finding.title for finding in report.unresolved_findings}
    assert "Liability cap interpretation" in unresolved_titles or report.overall_analysis_status in {
        OverallStatus.COMPLETE_WITH_UNRESOLVED_ISSUES,
        OverallStatus.INCOMPLETE,
    }
    assert not await is_review_interrupted("case_leave", settings=settings)
    pending_after = await get_pending_human_review_items("case_leave", settings=settings)
    assert pending_after == []


@pytest.mark.asyncio
async def test_company_policy_outcome_is_independent_of_general_review(tmp_path: Path) -> None:
    pdf_path = tmp_path / "policy.pdf"
    write_contract_pdf(pdf_path)
    policy_path = tmp_path / "policy.yaml"
    policy_path.write_text(
        """
policies:
  - policy_id: POL-PAY
    name: Payment period ceiling
    assigned_agent: FIN
    applicable_contract_types:
      - SERVICE_AGREEMENT
    criteria:
      - Invoices must be payable within 15 days
    evaluation_type: semantic
    severity: HIGH
    rationale: Treasury requires shorter payment cycles
""",
        encoding="utf-8",
    )
    from contract_analysis.rules.policies import load_company_policies_as_core

    policies = load_company_policies_as_core(policy_path)
    settings = _settings(tmp_path)
    payload = complete_review_payload()
    payload["evidence"].append(
        {
            "local_evidence_ref": "E2",
            "page_number": 1,
            "exact_quote": "Invoices are due within thirty (30) days.",
        }
    )
    payload["findings"] = [
        finding_draft(
            local_ref="F1",
            title="Contracting parties identified",
            description="Provider and Customer are named.",
            finding_type="CLEAR",
            rule_ids=["GEN-01"],
            criterion_ids=["GEN-01-C01"],
            evidence_refs=["E1"],
            severity="NONE",
            materiality="NON_MATERIAL",
        ),
        finding_draft(
            local_ref="F-PAY",
            title="Payment period exceeds company policy",
            description="Invoices are due within thirty (30) days, which exceeds the 15-day company threshold.",
            finding_type="RISK_IDENTIFIED",
            rule_ids=["FIN-02"],
            criterion_ids=["FIN-02-C01"],
            evidence_refs=["E2"],
            severity="HIGH",
            company_policy_ids=["POL-PAY"],
        ),
    ]
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_policy",
        interactive=False,
        company_policies=policies,
        company_policy_path=policy_path,
        review_model=FakeReviewModel([assistant_json(payload)]),
    )
    report = result["final_report"]
    assert report is not None
    general = finding_titled(result, "Contracting parties identified")
    policy_finding = finding_titled(result, "Payment period exceeds company policy")
    assert general.status == FindingStatus.CLEAR
    assert policy_finding.company_policy_ids == ["POL-PAY"]
    view = build_report_view(result)
    joined = " ".join(view.company_policy_evaluations)
    assert "POL-PAY" in joined
    assert "FAIL" in joined


@pytest.mark.asyncio
async def test_context_incompatibility_is_explicit_unsupported_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = tmp_path / "oversize.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)

    def _too_small(document, *, model: str):
        from contract_analysis.core.interfaces import UnsupportedContractError

        raise UnsupportedContractError(
            "Full contract text requires about 9000 tokens, which exceeds "
            "the conservative usable context of 100 tokens for model 'tiny-test'."
        )

    monkeypatch.setattr("contract_analysis.graph.nodes.require_full_context", _too_small)
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    result = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_context",
        interactive=False,
        review_model=model,
    )
    assert model.calls == []
    assert result["run_status"] == AnalysisRunStatus.FAILED
    assert any("unsupported input" in error.lower() for error in result.get("errors") or [])
    report = result["final_report"]
    assert report is not None
    assert report.overall_analysis_status == OverallStatus.FAILED
    issues = result.get("validation_issues") or {}
    assert any(issue.issue_type.value == "UNSUPPORTED_INPUT" for issue in issues.values())


@pytest.mark.asyncio
async def test_provider_failure_and_recursion_preserve_incomplete_state(tmp_path: Path) -> None:
    pdf_path = tmp_path / "fail.pdf"
    write_contract_pdf(pdf_path)
    settings = _settings(tmp_path)
    failed = await start_review(
        pdf_path=pdf_path,
        settings=settings,
        analysis_id="case_provider",
        interactive=False,
        review_model=FakeReviewModel(error=RuntimeError("provider unavailable")),
    )
    assert failed["run_status"] == AnalysisRunStatus.FAILED
    assert failed["final_report"].overall_analysis_status == OverallStatus.FAILED
    stored_failed = await get_review_state("case_provider", settings=settings)
    assert stored_failed is not None
    assert stored_failed.get("document") is not None

    looping_settings = _settings(tmp_path, langgraph_recursion_limit=3)
    looping = [
        assistant_tools(
            ToolCall(
                tool_call_id=f"call_{index}",
                name="lookup_page",
                arguments={"page_number": 1},
            )
        )
        for index in range(8)
    ]
    incomplete = await start_review(
        pdf_path=pdf_path,
        settings=looping_settings,
        analysis_id="case_recursion",
        interactive=False,
        review_model=FakeReviewModel(looping),
    )
    assert incomplete["run_status"] == AnalysisRunStatus.INCOMPLETE
    assert incomplete["final_report"].overall_analysis_status != OverallStatus.COMPLETE
    stored = await get_review_state("case_recursion", settings=looping_settings)
    assert stored is not None
    assert stored.get("document") is not None
    assert stored.get("recursion_limit") == 3


def test_active_path_does_not_import_obsolete_architecture() -> None:
    forbidden_modules = [
        "contract_analysis.planning",
        "contract_analysis.retrieval",
        "contract_analysis.graph.builder",
        "contract_analysis.agents.specialist",
        "contract_analysis.agents.verification",
    ]
    for name in forbidden_modules:
        assert name not in sys.modules
    import contract_analysis.cli as cli
    import contract_analysis.graph.execution as execution
    import contract_analysis.graph.nodes as nodes

    for module in (cli, execution, nodes):
        source = Path(module.__file__).read_text(encoding="utf-8")
        for token in (
            "chunk_document",
            "build_indexes",
            "analyze_task",
            "verify_findings",
            "Send(",
            "compile_analysis_graph",
        ):
            assert token not in source
