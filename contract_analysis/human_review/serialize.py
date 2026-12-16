"""JSON-safe interrupt payloads for LangGraph human review."""

from __future__ import annotations

from typing import Any

from contract_analysis.core.models import HumanReviewItem
from contract_analysis.core.state import AnalysisState


def review_item_to_payload(
    item: HumanReviewItem,
    state: AnalysisState,
) -> dict[str, Any]:
    """Build a checkpoint-serializable review package for graph interrupt."""
    document = state.get("document")
    chunks = {c.chunk_id: c for c in (state.get("clause_chunks") or [])}
    chunk_meta: list[dict[str, Any]] = []
    for ev in item.evidence:
        chunk = chunks.get(ev.chunk_id)
        chunk_meta.append(
            {
                "chunk_id": ev.chunk_id,
                "section_id": ev.section_id,
                "heading": chunk.heading if chunk else "",
                "parent_section_id": chunk.parent_section_id if chunk else None,
                "page_number": ev.page_number,
                "start_offset": ev.start_offset,
                "end_offset": ev.end_offset,
                "exact_quote": ev.exact_quote,
                "cross_references": list(chunk.cross_references) if chunk else [],
            }
        )
    rules = state.get("review_rules") or []
    criteria = [
        {"rule_id": r.rule_id, "name": r.name, "criteria": r.criteria}
        for r in rules
        if r.rule_id in item.related_rule_ids
    ]
    headings: dict[str, str] = {}
    for chunk in chunks.values():
        if chunk.section_id in item.related_sections:
            headings[chunk.section_id] = chunk.heading
    payload: dict[str, Any] = {
        "review_item": item.model_dump(mode="json"),
        "document_id": document.document_id if document else None,
        "filename": document.filename if document else None,
        "section_headings": headings,
        "evidence_details": chunk_meta,
        "rule_criteria": criteria,
        "remaining_unavailable_information": _remaining_gaps(item),
    }
    return payload


def payload_review_id(payload: dict[str, Any]) -> str:
    inner = payload.get("review_item") or payload
    return str(inner["review_id"])


def human_review_items_from_payloads(
    payloads: list[dict[str, Any]],
) -> list[HumanReviewItem]:
    items: list[HumanReviewItem] = []
    for payload in payloads:
        data = payload.get("review_item", payload)
        items.append(HumanReviewItem.model_validate(data))
    return items


def _remaining_gaps(item: HumanReviewItem) -> list[str]:
    gaps: list[str] = []
    if not item.evidence:
        gaps.append("No exact quotes attached to the review item.")
    if item.alternative_interpretations and len(item.alternative_interpretations) < 2:
        gaps.append("Only one interpretation documented; contradictory text may be missing.")
    return gaps