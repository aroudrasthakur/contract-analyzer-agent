"""Structured validation feedback for the next review-agent invocation."""

from __future__ import annotations

from contract_analysis.core.models import RoutingAction, ValidationIssue
from contract_analysis.core.state import ReviewState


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
            lines.append(" ".join(parts))
        return "\n".join(lines)

    def feedback_for_route(self, state: ReviewState, issues: list[ValidationIssue]) -> str:
        decision = state.get("routing_decision")
        action = getattr(decision, "action", None)
        lines = [self.feedback_for_issues(issues)] if issues else []
        if action == RoutingAction.REPAIR_RESPONSE:
            criteria = list(getattr(decision, "targeted_criterion_ids", []) or [])
            findings = list(getattr(decision, "targeted_finding_ids", []) or [])
            lines.extend(
                [
                    "TARGETED REPAIR REQUEST",
                    "Return a TargetedReviewResponse covering only the requested scope.",
                    f"affected_criterion_ids={criteria}",
                    f"affected_finding_ids={findings}",
                    "Preserve previously validated unrelated assessments.",
                ]
            )
        elif action == RoutingAction.INVESTIGATE_TARGETED:
            questions = [
                request.unresolved_question
                for request in (state.get("investigation_requests") or [])
            ]
            lines.extend(
                [
                    "TARGETED INVESTIGATION REQUEST",
                    "Return an InvestigationResponse for the authorized question.",
                    *[f"- {question}" for question in questions],
                ]
            )
        return "\n".join(line for line in lines if line)


def feedback_for_issues(issues: list[ValidationIssue]) -> str:
    return StructuredReviewFeedback().feedback_for_issues(issues)
