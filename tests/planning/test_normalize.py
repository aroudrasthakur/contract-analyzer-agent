"""Planner LLM draft normalization tests."""

from __future__ import annotations

from contract_analysis.core.models import Confidence, ContractType
from contract_analysis.planning.normalize import plan_draft_from_llm
from contract_analysis.planning.schemas import (
    PlanDraftLlm,
    PlanningClassificationDraft,
    PlanningEvidenceDraft,
    TaskDraft,
)
from contract_analysis.core.models import SpecialistRole
from tests.validation.conftest import make_document


def test_plan_draft_from_llm_ignores_bad_document_id() -> None:
    doc = make_document(page_text="Payment is due within thirty (30) days of invoice.")
    quote = "Payment is due within thirty (30) days of invoice."
    llm = PlanDraftLlm(
        classification=PlanningClassificationDraft(
            primary_type=ContractType.SERVICE_AGREEMENT,
            confidence=Confidence.HIGH,
            explanation="Services agreement with payment terms.",
            evidence=[
                PlanningEvidenceDraft(
                    document_id="not-a-valid-hash",
                    chunk_id="chunk_pay",
                    section_id="payment",
                    page_number=1,
                    exact_quote=quote,
                )
            ],
        ),
        rule_assignments=[],
        chunk_tags=[],
        tasks=[
            TaskDraft(
                agent_role=SpecialistRole.FINANCIAL,
                rule_ids=["FIN-01"],
                objective="Review payment terms.",
            )
        ],
    )
    draft = plan_draft_from_llm(llm, doc)
    assert draft.classification.primary_type == ContractType.SERVICE_AGREEMENT
    assert len(draft.classification.evidence) == 1
    assert draft.classification.evidence[0].document_id == doc.document_id