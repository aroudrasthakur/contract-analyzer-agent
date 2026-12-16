"""Terminal rendering for human review items (no graph input)."""

from __future__ import annotations

from contract_analysis.core.models import HumanReviewItem
from contract_analysis.human_review.serialize import review_item_to_payload
from contract_analysis.core.state import AnalysisState


def format_review_item_terminal(
    item: HumanReviewItem,
    state: AnalysisState | None = None,
) -> str:
    """Human-readable review package for CLI display."""
    lines: list[str] = []
    if state:
        payload = review_item_to_payload(item, state)
        filename = payload.get("filename") or "(unknown)"
        document_id = payload.get("document_id") or "(unknown)"
        lines.append(f"Contract: {filename} ({document_id})")
    lines.extend(
        [
            f"Review ID: {item.review_id}",
            f"Issue type: {item.issue_type.value}",
            f"Title: {item.title}",
            "",
            item.explanation,
            "",
            "Evidence:",
        ]
    )
    if not item.evidence:
        lines.append("  (no exact quotes attached)")
    for idx, ev in enumerate(item.evidence, start=1):
        lines.append(
            f"  [{idx}] Section {ev.section_id} p.{ev.page_number} "
            f"offsets {ev.start_offset}-{ev.end_offset}"
        )
        lines.append(f'      "{ev.exact_quote}"')
    if item.related_rule_ids:
        lines.append("")
        lines.append(f"Related rules: {', '.join(item.related_rule_ids)}")
    if item.related_sections:
        lines.append(f"Related sections: {', '.join(item.related_sections)}")
    if item.investigations_performed:
        lines.append("")
        lines.append("Investigations already performed:")
        for step in item.investigations_performed:
            lines.append(f"  - {step}")
    if item.alternative_interpretations:
        lines.append("")
        lines.append("Alternative interpretations:")
        for idx, alt in enumerate(item.alternative_interpretations, start=1):
            lines.append(f"  {idx}. {alt}")
    if item.implications:
        lines.append("")
        lines.append(f"Implications: {item.implications}")
    if item.recommended_action:
        lines.append(f"Recommended action: {item.recommended_action}")
    lines.extend(
        [
            "",
            "Options:",
            "  1. Accept one of the listed interpretations (justification required)",
            "  2. Provide a different interpretation with justification",
            "  3. Leave the issue unresolved for further clarification",
        ]
    )
    return "\n".join(lines)