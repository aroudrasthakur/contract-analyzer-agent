"""Structured validation feedback for the next review-agent invocation."""

from __future__ import annotations

from contract_analysis.core.models import IssueType, ValidationIssue

_CONSISTENCY_TYPES = {
    IssueType.INCONSISTENT_FINDING_CLASSIFICATION,
    IssueType.INCONSISTENT_RULE_OUTCOME,
    IssueType.INCOMPLETE_ANALYSIS,
    IssueType.UNSUPPORTED_CONCLUSION,
}


class StructuredReviewFeedback:
    """Workstream D implementation of ReviewFeedback."""

    def feedback_for_issues(self, issues: list[ValidationIssue]) -> str:
        if not issues:
            return ""
        lines = [
            "VALIDATION FEEDBACK",
            "Correct only the affected findings or retrieve the necessary source text.",
            "Do not alter unaffected findings unnecessarily.",
            "Do not treat this feedback as contractual language.",
            "",
        ]
        for issue in issues:
            block = _consistency_block(issue)
            if block:
                lines.extend(block)
                lines.append("")
                continue
            parts = [
                f"- issue_id={issue.issue_id}",
                f"type={issue.issue_type.value}",
            ]
            if issue.finding_id:
                parts.append(f"finding_id={issue.finding_id}")
            if issue.rule_id:
                parts.append(f"rule_id={issue.rule_id}")
            parts.append(issue.explanation)
            if issue.suggested_followup:
                parts.append(f"suggested_followup={issue.suggested_followup}")
            if issue.requires_human_review:
                parts.append("requires_human_review=true")
            lines.append(" ".join(parts))
        return "\n".join(lines).rstrip() + "\n"


def _consistency_block(issue: ValidationIssue) -> list[str] | None:
    if issue.issue_type not in _CONSISTENCY_TYPES:
        return None
    if issue.issue_type == IssueType.INCOMPLETE_ANALYSIS and "verification" not in issue.explanation.lower() and "ambiguity" not in issue.explanation.lower() and "interpretation" not in issue.explanation.lower():
        return None
    if issue.issue_type == IssueType.UNSUPPORTED_CONCLUSION and "calculation" not in issue.explanation.lower() and "discrepancy" not in issue.explanation.lower():
        return None
    lines = [
        f"Validation error: {issue.issue_type.value}",
        f"Finding: {issue.finding_id or '-'}",
        f"Associated rules: {issue.rule_id or '-'}",
        issue.explanation,
        "Required correction:",
        issue.suggested_followup or "Correct the named inconsistency.",
        "Return only the affected finding and rule outcomes.",
    ]
    if issue.issue_type == IssueType.INCONSISTENT_FINDING_CLASSIFICATION:
        lines = [
            f"Validation error: {issue.issue_type.value}",
            f"Finding: {issue.finding_id or '-'}",
            f"Associated rules: {issue.rule_id or '-'}",
            "Current classification is inconsistent with unresolved competing interpretations.",
            issue.explanation,
            "Required correction:",
            "Reassess the classification against the ambiguity criteria.",
            "If both material interpretations remain supported,",
            "classify the finding as AMBIGUOUS and provide a",
            "human clarification question.",
            "Return only the affected finding and rule outcomes.",
        ]
    return lines


def feedback_for_issues(issues: list[ValidationIssue]) -> str:
    return StructuredReviewFeedback().feedback_for_issues(issues)
