from __future__ import annotations

import asyncio

import pytest

from contract_analysis.agents import analyze_task
from contract_analysis.agents.findings import finding_from_draft
from contract_analysis.agents.schemas import FindingDraft
from contract_analysis.agents.runtime import LLMResponse, LLMToolCall
from contract_analysis.agents.schemas import SpecialistFindingsOutput
from contract_analysis.core.models import (
    FindingStatus,
    ReviewRule,
    Severity,
    SpecialistRole,
)
from tests.agents.conftest import (
    CLAUSE_A,
    MockRuntime,
    findings_output_for_rules,
    make_task,
)


def test_finding_from_draft_coerces_incompatible_severity(sample_document) -> None:
    draft = FindingDraft(
        rule_id="LIF-01",
        title="Effective date",
        observation="Effective date is stated.",
        status=FindingStatus.CLEAR,
        severity=Severity.HIGH,
        reasoning="Model returned HIGH severity for CLEAR.",
    )
    finding = finding_from_draft(
        draft,
        task_id="task_coerce",
        agent_role=SpecialistRole.LIFECYCLE,
        document=sample_document,
    )
    assert finding.severity == Severity.LOW


@pytest.mark.asyncio
async def test_analyze_task_returns_valid_findings(analysis_state, mock_runtime) -> None:
    task = make_task()
    findings = await analyze_task(task, analysis_state, mock_runtime)
    assert len(findings) == 2
    rule_ids = {f.rule_id for f in findings}
    assert rule_ids == {"FIN-01", "FIN-02"}
    for finding in findings:
        finding.model_validate(finding.model_dump())
        if finding.status == FindingStatus.CLEAR:
            assert finding.severity in (Severity.NONE, Severity.LOW)


@pytest.mark.asyncio
async def test_missing_rule_generates_unverified_record(
    analysis_state, sample_rules, sample_chunks
) -> None:
    runtime = MockRuntime(chunks=sample_chunks)
    runtime.llm_queue.append(LLMResponse(content="done"))
    runtime.structured_queue.append(
        SpecialistFindingsOutput.model_validate(
            {
                "findings": [
                    {
                        "rule_id": "FIN-01",
                        "title": "Only one",
                        "observation": "Partial",
                        "status": FindingStatus.CLEAR,
                        "severity": Severity.NONE,
                        "reasoning": "r",
                        "evidence": [
                            {
                                "chunk_id": "chunk_payment",
                                "section_id": "sec_payment",
                                "page_number": 1,
                                "exact_quote": CLAUSE_A[:12],
                            }
                        ],
                    }
                ]
            }
        )
    )
    task = make_task()
    findings = await analyze_task(task, analysis_state, runtime)
    fin02 = next(f for f in findings if f.rule_id == "FIN-02")
    assert fin02.status == FindingStatus.UNVERIFIED


@pytest.mark.asyncio
async def test_contradictory_evidence_can_surface_ambiguous(
    analysis_state, sample_chunks
) -> None:
    runtime = MockRuntime(chunks=sample_chunks)
    runtime.llm_queue.append(LLMResponse(content="done"))
    runtime.structured_queue.append(
        SpecialistFindingsOutput.model_validate(
            {
                "findings": [
                    {
                        "rule_id": "FIN-01",
                        "title": "Conflicting payment terms",
                        "observation": "Deadlines conflict.",
                        "status": FindingStatus.AMBIGUOUS,
                        "severity": Severity.MEDIUM,
                        "reasoning": "Two clauses support different deadlines.",
                        "alternative_interpretations": [
                            "30-day invoice terms apply.",
                            "Exception in Section 9 overrides.",
                        ],
                        "evidence": [
                            {
                                "chunk_id": "chunk_payment",
                                "section_id": "sec_payment",
                                "page_number": 1,
                                "exact_quote": CLAUSE_A[:15],
                            }
                        ],
                    },
                    {
                        "rule_id": "FIN-02",
                        "title": "Fee caps",
                        "observation": "Cap referenced.",
                        "status": FindingStatus.CLEAR,
                        "severity": Severity.NONE,
                        "reasoning": "Liability cap language present.",
                        "evidence": [
                            {
                                "chunk_id": "chunk_liability",
                                "section_id": "sec_liability",
                                "page_number": 1,
                                "exact_quote": "liability shall",
                            }
                        ],
                    },
                ]
            }
        )
    )
    findings = await analyze_task(make_task(), analysis_state, runtime)
    amb = next(f for f in findings if f.rule_id == "FIN-01")
    assert amb.status == FindingStatus.AMBIGUOUS
    assert amb.alternative_interpretations


@pytest.mark.asyncio
async def test_concurrent_specialist_invocations(
    analysis_state, sample_chunks, sample_rules
) -> None:
    async def run_for_role(role: SpecialistRole, rule_id: str):
        runtime = MockRuntime(chunks=sample_chunks)
        runtime.llm_queue.append(LLMResponse(content="done"))
        rule = next(r for r in sample_rules if r.rule_id == rule_id)
        runtime.structured_queue.append(findings_output_for_rules([rule]))
        task = make_task(rule_ids=[rule_id])
        task = task.model_copy(update={"agent_role": role, "task_id": f"task_{rule_id}"})
        return await analyze_task(task, analysis_state, runtime)

    roles = [
        (SpecialistRole.FINANCIAL, "FIN-01"),
        (SpecialistRole.FINANCIAL, "FIN-02"),
    ]
    results = await asyncio.gather(*(run_for_role(r, rid) for r, rid in roles))
    assert len(results) == 2
    assert results[0][0].task_id != results[1][0].task_id