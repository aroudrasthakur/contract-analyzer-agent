"""JSON-safe interrupt payloads for LangGraph human review."""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.models import HumanReviewItem
from contract_analysis.human_review.package import package_from_review_item


def review_item_to_payload(
    item: HumanReviewItem,
    state: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a checkpoint-serializable review package for graph interrupt."""
    document = state.get("document")
    evidence_details: list[dict[str, Any]] = []
    for ev in item.evidence:
        evidence_details.append(
            {
                "section_id": ev.section_id,
                "page_number": ev.page_number,
                "start_offset": ev.start_offset,
                "end_offset": ev.end_offset,
                "exact_quote": ev.exact_quote,
            }
        )
    rules = state.get("review_rules") or []
    criteria = [
        {"rule_id": r.rule_id, "name": r.name, "criteria": r.criteria}
        for r in rules
        if r.rule_id in item.related_rule_ids
    ]
    headings = {section_id: section_id for section_id in item.related_sections if section_id}
    package = package_from_review_item(item)
    payload: dict[str, Any] = {
        "review_item": item.model_dump(mode="json"),
        "document_id": document.document_id if document else None,
        "filename": document.filename if document else None,
        "section_headings": headings,
        "evidence_details": evidence_details,
        "rule_criteria": criteria,
        "remaining_unavailable_information": _remaining_gaps(item, package.additional_information),
        "page_numbers": list(package.page_numbers),
        "affected_parties": list(package.affected_parties),
        "question": package.question,
        "severity": package.severity.value,
        "confidence": package.confidence.value,
        "resolution_status": package.resolution_status.value,
        "interpretations": [
            {
                "text": option.text,
                "consequences": option.consequences,
                "evidence": [ev.model_dump(mode="json") for ev in option.evidence],
            }
            for option in package.interpretations
        ],
        "additional_information": list(package.additional_information),
        "related_finding_ids": list(item.related_finding_ids),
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


def _remaining_gaps(
    item: HumanReviewItem, additional_information: list[str]
) -> list[str]:
    gaps: list[str] = list(additional_information)
    if not item.evidence:
        gaps.append("No exact quotes attached to the review item.")
    if item.alternative_interpretations and len(item.alternative_interpretations) < 2:
        gaps.append("Only one interpretation documented; contradictory text may be missing.")
    return list(dict.fromkeys(gaps))
