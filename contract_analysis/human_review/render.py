"""Terminal rendering for human review items (no graph input)."""

from __future__ import annotations

from typing import Any, Mapping

from contract_analysis.core.models import HumanReviewItem, IssueType
from contract_analysis.human_review.package import package_from_review_item
from contract_analysis.human_review.serialize import review_item_to_payload


def format_review_item_terminal(
    item: HumanReviewItem,
    state: Mapping[str, Any] | None = None,
) -> str:
    """Human-readable review package for CLI display."""
    package = package_from_review_item(item)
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
            f"Severity: {package.severity.value}",
            f"Confidence: {package.confidence.value}",
            f"Resolution status: {package.resolution_status.value}",
            "",
            item.explanation,
            "",
            "Evidence:",
        ]
    )
    if not item.evidence:
        lines.append("  (no exact quotes attached)")
    for idx, ev in enumerate(item.evidence, start=1):
        section = ev.section_id or "-"
        lines.append(
            f"  [{idx}] Section {section} p.{ev.page_number} "
            f"offsets {ev.start_offset}-{ev.end_offset}"
        )
        lines.append(f'      "{ev.exact_quote}"')
    if item.related_finding_ids:
        lines.append("")
        lines.append(f"Related findings: {', '.join(item.related_finding_ids)}")
    if item.related_rule_ids:
        lines.append(f"Related rules: {', '.join(item.related_rule_ids)}")
    if item.related_sections:
        lines.append(f"Related sections: {', '.join(item.related_sections)}")
    if package.page_numbers:
        lines.append(
            "Source pages: " + ", ".join(str(p) for p in package.page_numbers)
        )
    if package.affected_parties:
        lines.append("Affected parties: " + ", ".join(package.affected_parties))
    investigations = [
        step
        for step in item.investigations_performed
        if not step.startswith(
            (
                "severity:",
                "confidence:",
                "resolution:",
                "pages:",
                "parties:",
                "question:",
                "additional:",
                "interp:",
            )
        )
    ]
    if investigations:
        lines.append("")
        lines.append("Investigations already performed:")
        for step in investigations:
            lines.append(f"  - {step}")
    if package.interpretations:
        lines.append("")
        lines.append("Alternative interpretations:")
        for idx, option in enumerate(package.interpretations, start=1):
            lines.append(f"  {idx}. {option.text}")
            if option.consequences:
                lines.append(f"     Consequences: {option.consequences}")
            for ev in option.evidence:
                lines.append(
                    f'     Evidence p.{ev.page_number}: "{ev.exact_quote}"'
                )
    elif item.alternative_interpretations:
        lines.append("")
        lines.append("Alternative interpretations:")
        for idx, alt in enumerate(item.alternative_interpretations, start=1):
            lines.append(f"  {idx}. {alt}")
    if package.additional_information:
        lines.append("")
        lines.append("Additional information required:")
        for info in package.additional_information:
            lines.append(f"  - {info}")
    if item.implications:
        lines.append("")
        lines.append(f"Implications: {item.implications}")
    question = package.question or item.recommended_action
    if question:
        lines.append("")
        lines.append(f"Question: {question}")
    if item.recommended_action and item.recommended_action != question:
        lines.append(f"Recommended action: {item.recommended_action}")
    lines.extend(["", "Options:"])
    if item.issue_type == IssueType.MISSING_INFORMATION:
        lines.append("  2. Provide the missing information with justification")
    else:
        lines.extend([
            "  1. Accept one of the listed interpretations (justification required)",
            "  2. Provide a different interpretation with justification",
        ])
    lines.append("  3. Leave the issue unresolved for further clarification")
    return "\n".join(lines)
