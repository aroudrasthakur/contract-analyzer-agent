from __future__ import annotations

import pytest

from contract_analysis.agents import verify_findings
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