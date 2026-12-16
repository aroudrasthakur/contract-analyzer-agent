"""Normalize planner LLM drafts into strict core models."""

from __future__ import annotations

from contract_analysis.agents.findings import locate_quote_offsets
from contract_analysis.core.models import (
    ContractClassification,
    Document,
    Evidence,
    RuleAssignment,
)
from contract_analysis.planning.schemas import (
    PlanDraft,
    PlanDraftLlm,
    PlanningClassificationDraft,
    PlanningEvidenceDraft,
    PlanningRuleAssignmentDraft,
)


def _evidence_from_planning_draft(
    draft: PlanningEvidenceDraft,
    document: Document,
) -> Evidence | None:
    quote = draft.exact_quote.strip()
    if not quote or draft.page_number < 1:
        return None
    offsets = locate_quote_offsets(
        document,
        page_number=draft.page_number,
        exact_quote=quote,
    )
    if offsets is None:
        if draft.end_offset > draft.start_offset >= 0:
            page_idx = draft.page_number - 1
            if page_idx < len(document.pages):
                page_text = document.pages[page_idx].text
                start, end = draft.start_offset, draft.end_offset
                if end <= len(page_text) and page_text[start:end] == quote:
                    offsets = (start, end)
        if offsets is None:
            return None
    start, end = offsets
    try:
        return Evidence(
            document_id=document.document_id,
            chunk_id=draft.chunk_id or "unknown",
            section_id=draft.section_id,
            page_number=draft.page_number,
            exact_quote=quote,
            start_offset=start,
            end_offset=end,
        )
    except ValueError:
        return None


def _evidence_list(
    drafts: list[PlanningEvidenceDraft],
    document: Document,
) -> list[Evidence]:
    resolved: list[Evidence] = []
    for item in drafts:
        evidence = _evidence_from_planning_draft(item, document)
        if evidence is not None:
            resolved.append(evidence)
    return resolved


def _classification_from_draft(
    draft: PlanningClassificationDraft,
    document: Document,
) -> ContractClassification:
    return ContractClassification(
        primary_type=draft.primary_type,
        secondary_types=list(draft.secondary_types),
        confidence=draft.confidence,
        explanation=draft.explanation,
        evidence=_evidence_list(draft.evidence, document),
    )


def _assignment_from_draft(
    draft: PlanningRuleAssignmentDraft,
    document: Document,
) -> RuleAssignment:
    return RuleAssignment(
        rule_id=draft.rule_id,
        applicable=draft.applicable,
        applicability_reason=draft.applicability_reason,
        initial_chunk_ids=list(draft.initial_chunk_ids),
        supporting_evidence=_evidence_list(draft.supporting_evidence, document),
    )


def plan_draft_from_llm(llm: PlanDraftLlm, document: Document) -> PlanDraft:
    """Convert a relaxed planner structured response into a strict ``PlanDraft``."""
    return PlanDraft(
        classification=_classification_from_draft(llm.classification, document),
        rule_assignments=[
            _assignment_from_draft(item, document) for item in llm.rule_assignments
        ],
        chunk_tags=list(llm.chunk_tags),
        tasks=list(llm.tasks),
    )