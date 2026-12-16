from __future__ import annotations

import pytest

from contract_analysis.agents import verify_findings
from contract_analysis.agents.findings import locate_quote_offsets, reconcile_false_section_absence
from contract_analysis.agents.runtime import LLMResponse
from contract_analysis.agents.schemas import VerificationOutput
from contract_analysis.core.models import (
    Evidence,
    Finding,
    FindingRecord,
    FindingStatus,
    IssueType,
    Severity,
    SpecialistRole,
    Verdict,
)
from contract_analysis.core.ids import stable_id
from tests.agents.conftest import CLAUSE_A, DOC_ID, MockRuntime


def _finding_record(
    *,
    status: FindingStatus = FindingStatus.CLEAR,
    rule_id: str = "FIN-01",
) -> FindingRecord:
    quote = CLAUSE_A[:18]
    finding = Finding(
        finding_id=stable_id("finding", "task_financial_1", rule_id),
        task_id="task_financial_1",
        agent_role=SpecialistRole.FINANCIAL,
        rule_id=rule_id,
        title="Payment timing",
        observation="Payment due after invoice.",
        status=status,
        severity=Severity.NONE if status == FindingStatus.CLEAR else Severity.MEDIUM,
        reasoning="Supported by payment clause.",
        evidence=[
            Evidence(
                document_id=DOC_ID,
                chunk_id="chunk_payment",
                section_id="sec_payment",
                page_number=1,
                exact_quote=quote,
                start_offset=0,
                end_offset=len(quote),
            )
        ],
    )
    return FindingRecord(
        finding_id=finding.finding_id,
        current_revision=1,
        current=finding,
    )


@pytest.mark.asyncio
async def test_verification_supported_finding(analysis_state) -> None:
    record = _finding_record()
    analysis_state["findings"] = {record.finding_id: record}
    runtime = MockRuntime()
    runtime.llm_queue.append(LLMResponse(content="done"))
    runtime.structured_queue.append(
        VerificationOutput(
            finding_id=record.finding_id,
            verdict=Verdict.SUPPORTED,
            explanation="Evidence matches the payment clause.",
            validation_issues=[],
        )
    )
    results = await verify_findings(analysis_state, runtime)
    assert len(results) == 1
    assert results[0].verdict == Verdict.SUPPORTED


@pytest.mark.asyncio
async def test_verification_rejects_unsupported(analysis_state) -> None:
    record = _finding_record(status=FindingStatus.RISK_IDENTIFIED)
    record.current.severity = Severity.HIGH
    analysis_state["findings"] = {record.finding_id: record}
    runtime = MockRuntime()
    runtime.llm_queue.append(LLMResponse(content="done"))
    runtime.structured_queue.append(
        VerificationOutput(
            finding_id=record.finding_id,
            verdict=Verdict.UNSUPPORTED,
            explanation="Evidence does not establish the alleged risk.",
            validation_issues=[
                {
                    "issue_type": IssueType.UNSUPPORTED_CONCLUSION,
                    "explanation": "Quote addresses timing only.",
                    "requires_human_review": True,
                }
            ],
        )
    )
    results = await verify_findings(analysis_state, runtime)
    assert results[0].verdict == Verdict.UNSUPPORTED
    assert results[0].validation_issues[0].issue_type == IssueType.UNSUPPORTED_CONCLUSION


@pytest.mark.asyncio
async def test_verification_recognizes_overlooked_exception(analysis_state) -> None:
    record = _finding_record(status=FindingStatus.RISK_IDENTIFIED)
    record.current.severity = Severity.MEDIUM
    analysis_state["findings"] = {record.finding_id: record}
    runtime = MockRuntime()
    runtime.llm_queue.append(LLMResponse(content="done"))
    runtime.structured_queue.append(
        VerificationOutput(
            finding_id=record.finding_id,
            verdict=Verdict.PARTIALLY_SUPPORTED,
            explanation="Exception in Section 9 limits liability and was not reflected.",
            validation_issues=[
                {
                    "issue_type": IssueType.OVERLOOKED_EXCEPTION,
                    "explanation": "Section 9 exception applies to the liability cap.",
                    "related_chunk_ids": ["chunk_liability"],
                }
            ],
        )
    )
    results = await verify_findings(analysis_state, runtime)
    assert results[0].verdict == Verdict.PARTIALLY_SUPPORTED
    assert any(
        i.issue_type == IssueType.OVERLOOKED_EXCEPTION for i in results[0].validation_issues
    )


@pytest.mark.asyncio
async def test_verification_continues_after_schema_failure(analysis_state) -> None:
    first = _finding_record(rule_id="FIN-01")
    second = _finding_record(rule_id="FIN-02")
    analysis_state["findings"] = {
        first.finding_id: first,
        second.finding_id: second,
    }
    runtime = MockRuntime()
    runtime.structured_queue.append({"finding_id": "not-a-verdict"})
    runtime.structured_queue.append(
        VerificationOutput(
            finding_id=second.finding_id,
            verdict=Verdict.SUPPORTED,
            explanation="Second finding is supported.",
        )
    )
    results = await verify_findings(analysis_state, runtime)
    assert len(results) == 1
    assert results[0].verdict == Verdict.SUPPORTED


def test_locate_quote_collapses_line_breaks() -> None:
    from contract_analysis.core.models import Document, ExtractionStatus, Page

    page = "The cap is USD\n120,000 in aggregate."
    document = Document(
        document_id=DOC_ID,
        filename="inline.pdf",
        page_count=1,
        pages=[Page(page_number=1, text=page, extraction_status=ExtractionStatus.COMPLETE)],
    )
    offsets = locate_quote_offsets(
        document,
        page_number=1,
        exact_quote="The cap is USD 120,000 in aggregate.",
    )
    assert offsets == (0, len(page))


def test_false_absence_claim_is_downgraded() -> None:
    from contract_analysis.core.models import ClauseChunk, SourceSpan

    chunk = ClauseChunk(
        chunk_id="chunk_11",
        document_id=DOC_ID,
        section_id="11.2",
        heading="Use of confidential information",
        text="11.2 Each Party will use Confidential Information only to perform the Agreement.",
        page_numbers=[1],
        source_spans=[SourceSpan(page_number=1, start_offset=0, end_offset=20)],
    )
    finding = Finding(
        finding_id="f_cmp",
        task_id="task_cmp",
        agent_role=SpecialistRole.COMPLETENESS,
        rule_id="CMP-02",
        title="Contradictions",
        observation="Section 11.2 is not found in the supplied evidence.",
        status=FindingStatus.AMBIGUOUS,
        severity=Severity.MEDIUM,
        reasoning="Could not compare the cross-reference.",
        alternative_interpretations=["A", "B"],
    )
    updated = reconcile_false_section_absence(finding, [chunk])
    assert updated.status == FindingStatus.UNVERIFIED
    assert "11.2" in updated.observation
    assert "chunk_11" in updated.related_chunk_ids