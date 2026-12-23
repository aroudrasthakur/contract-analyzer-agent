"""Structured validation feedback for the next review-agent invocation."""

from __future__ import annotations

from contract_analysis.core.models import ValidationIssue


class StructuredReviewFeedback:
    """Workstream D implementation of ReviewFeedback."""

    def feedback_for_issues(self, issues: list[ValidationIssue]) -> str:
        if not issues:
            return ""
        open_issues = [
            issue
            for issue in issues
            if not str(issue.explanation).startswith("Resolved:")
        ]
        if not open_issues:
            return ""
        lines = [
            "VALIDATION FEEDBACK",
            "Correct only the named finding, rule, or review item.",
            "Reassess the cited field against the source text.",
            "Do not change classification unless the evidence requires it.",
            "Do not alter unaffected findings unnecessarily.",
            "Do not treat this feedback as contractual language.",
            "",
        ]
        for issue in open_issues:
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
        return "\n".join(lines)


def feedback_for_issues(issues: list[ValidationIssue]) -> str:
    return StructuredReviewFeedback().feedback_for_issues(issues)
