"""Fixtures for planning tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from contract_analysis.core.models import (
    ChunkTag,
    ClauseChunk,
    Confidence,
    ContractClassification,
    ContractType,
    RuleAssignment,
    SourceSpan,
    SpecialistRole,
)
from contract_analysis.core.state import initial_state
from contract_analysis.planning.schemas import PlanDraft, PlanDraftLlm, TaskDraft
from contract_analysis.rules import load_general_rules
from tests.core.conftest import DOC_ID

PARTY_TEXT = (
    "This Services Agreement is entered into by Alpha Corp, a Delaware corporation, "
    'and Beta LLC ("Customer").'
)
PAYMENT_TEXT = (
    "Customer shall pay fees of $10,000 within thirty (30) days of invoice."
)
TERM_TEXT = (
    "Either party may terminate this Agreement upon thirty (30) days written notice."
)


@pytest.fixture
def sample_chunks() -> list[ClauseChunk]:
    span_party = SourceSpan(page_number=1, start_offset=0, end_offset=len(PARTY_TEXT))
    span_payment = SourceSpan(
        page_number=1, start_offset=0, end_offset=len(PAYMENT_TEXT)
    )
    span_term = SourceSpan(page_number=1, start_offset=0, end_offset=len(TERM_TEXT))
    return [
        ClauseChunk(
            chunk_id="chunk_parties",
            document_id=DOC_ID,
            section_id="sec_1",
            heading="Parties",
            text=PARTY_TEXT,
            page_numbers=[1],
            source_spans=[span_party],
        ),
        ClauseChunk(
            chunk_id="chunk_payment",
            document_id=DOC_ID,
            section_id="sec_2",
            heading="Fees",
            text=PAYMENT_TEXT,
            page_numbers=[1],
            source_spans=[span_payment],
        ),
        ClauseChunk(
            chunk_id="chunk_termination",
            document_id=DOC_ID,
            section_id="sec_3",
            heading="Termination",
            text=TERM_TEXT,
            page_numbers=[1],
            source_spans=[span_term],
        ),
    ]


@pytest.fixture
def planning_state(sample_document, sample_chunks):
    state = initial_state(sample_document, review_rules=load_general_rules())
    state["clause_chunks"] = sample_chunks
    return state


def make_valid_plan_draft(chunks: list[ClauseChunk]) -> PlanDraft:
    rules = load_general_rules()
    assignments = [
        RuleAssignment(
            rule_id=rule.rule_id,
            applicable=True,
            applicability_reason="Default applicable for test plan.",
        )
        for rule in rules
    ]
    chunk_tags = [
        ChunkTag(
            chunk_id=chunks[0].chunk_id,
            topics=["parties"],
            rule_ids=["GEN-01", "GEN-02"],
            agent_roles=[SpecialistRole.COMPLETENESS],
            rationale="Party identification section.",
        ),
        ChunkTag(
            chunk_id=chunks[1].chunk_id,
            topics=["payment"],
            rule_ids=["FIN-01", "FIN-02"],
            agent_roles=[SpecialistRole.FINANCIAL],
            rationale="Payment clause.",
        ),
        ChunkTag(
            chunk_id=chunks[2].chunk_id,
            topics=["termination"],
            rule_ids=["LIF-03"],
            agent_roles=[SpecialistRole.LIFECYCLE, SpecialistRole.FINANCIAL],
            rationale="Termination may affect financial exposure.",
        ),
    ]
    tasks = [
        TaskDraft(
            agent_role=SpecialistRole.COMPLETENESS,
            rule_ids=[r.rule_id for r in rules if r.assigned_agent == SpecialistRole.COMPLETENESS],
            initial_chunk_ids=[chunks[0].chunk_id],
            objective="Review completeness and contract metadata.",
        ),
        TaskDraft(
            agent_role=SpecialistRole.FINANCIAL,
            rule_ids=[r.rule_id for r in rules if r.assigned_agent == SpecialistRole.FINANCIAL],
            initial_chunk_ids=[chunks[1].chunk_id, chunks[2].chunk_id],
            objective="Analyze payment and financial consistency.",
        ),
        TaskDraft(
            agent_role=SpecialistRole.LIFECYCLE,
            rule_ids=[r.rule_id for r in rules if r.assigned_agent == SpecialistRole.LIFECYCLE],
            initial_chunk_ids=[chunks[2].chunk_id],
            objective="Analyze lifecycle and termination.",
        ),
        TaskDraft(
            agent_role=SpecialistRole.OBLIGATIONS,
            rule_ids=[r.rule_id for r in rules if r.assigned_agent == SpecialistRole.OBLIGATIONS],
            initial_chunk_ids=[],
            objective="Search for performance obligations even if sparse in opening sections.",
        ),
        TaskDraft(
            agent_role=SpecialistRole.LEGAL_RISK,
            rule_ids=[r.rule_id for r in rules if r.assigned_agent == SpecialistRole.LEGAL_RISK],
            initial_chunk_ids=[],
            objective="Search for liability, IP, and dispute terms.",
        ),
    ]
    return PlanDraft(
        classification=ContractClassification(
            primary_type=ContractType.SERVICE_AGREEMENT,
            secondary_types=[],
            confidence=Confidence.MEDIUM,
            explanation="Services and payment terms support a service agreement classification.",
            evidence=[],
        ),
        rule_assignments=assignments,
        chunk_tags=chunk_tags,
        tasks=tasks,
    )


@dataclass
class MockPlanningRuntime:
    budget_available: bool = True
    responses: list[Any] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)

    async def structured_llm(
        self,
        *,
        operation: str,
        system_prompt: str,
        user_prompt: str,
        response_model: type,
    ):
        self.calls.append(operation)
        if not self.responses:
            raise RuntimeError("no mock response configured")
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        if isinstance(value, response_model):
            return value
        if isinstance(value, PlanDraft) and response_model is PlanDraftLlm:
            return PlanDraftLlm.model_validate(value.model_dump(mode="json"))
        return response_model.model_validate(value)

    def planning_budget_available(self) -> bool:
        return self.budget_available