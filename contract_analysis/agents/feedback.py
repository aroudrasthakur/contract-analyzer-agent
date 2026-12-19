"""Structured validation feedback for the next review-agent invocation."""

from __future__ import annotations

from contract_analysis.agents.prompts import HUMAN_CLARIFICATION_PROMPT, INVESTIGATION_PROMPT, REPAIR_PROMPT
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

    def feedback_for_route(
        self, state: ReviewState, issues: list[ValidationIssue], *, schema_name: str | None = None
    ) -> str:
        decision = state.get("routing_decision")
        action = getattr(decision, "action", None)
        ctx = state.get("observability_context") or {}
        if schema_name is None:
            schema_name = "TargetedReviewResponse" if action == RoutingAction.REPAIR_RESPONSE else "InvestigationResponse"
        # Do not tell a model to patch a review that was never parsed.
        if action == RoutingAction.REPAIR_RESPONSE and schema_name == "ReviewResponse":
            return "\n".join([
                "STRUCTURED OUTPUT PARSING FAILURE",
                str(ctx.get("parse_error") or "The preceding response could not be accepted."),
                "Return a ReviewResponse with the requested initial criterion batch, grounded evidence, and completed open-ended review.",
                "Return a complete replacement response, not a targeted correction.",
            ])
        # Coverage IDs are listed once below; thousands of repeated explanatory
        # sentences are not useful repair instructions.
        detailed = [issue for issue in issues if issue.issue_type.value != "MISSING_RULE_EVALUATION"]
        target_ids = set(getattr(decision, "targeted_finding_ids", []) or [])
        detailed = [issue for issue in detailed if not issue.finding_id or issue.finding_id in target_ids]
        lines = [self.feedback_for_issues(detailed[:20])] if detailed else []
        if action == RoutingAction.REPAIR_RESPONSE:
            if ctx.get("parse_error"):
                lines.extend(["STRUCTURED OUTPUT PARSING FAILURE", str(ctx["parse_error"])])
            criteria = list(getattr(decision, "targeted_criterion_ids", []) or [])
            findings = list(getattr(decision, "targeted_finding_ids", []) or [])
            lines.extend(
                [
                    "TARGETED REPAIR REQUEST",
                    (HUMAN_CLARIFICATION_PROMPT if ctx.get("human_requires_reassessment") else INVESTIGATION_PROMPT)
                        if schema_name == "InvestigationResponse" else REPAIR_PROMPT,
                    f"Return a {schema_name} covering only the requested scope.",
                    f"affected_criterion_ids={criteria}",
                    f"affected_finding_ids={findings}",
                    "Preserve previously validated unrelated assessments.",
                    *[f"Validation error: {str(error)[:400]}" for error in ctx.get("validation_errors", [])[:20]
                      if not str(error).startswith("missing criterion assessments:")],
                    *(["Complete open-ended review and return open_ended_review_status."]
                      if schema_name == "TargetedReviewResponse" and state.get("open_ended_review_status") != "ASSESSED" else []),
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
                    INVESTIGATION_PROMPT,
                    "Return an InvestigationResponse for the authorized question.",
                    *[f"- {question}" for question in questions],
                ]
            )
        return "\n".join(line for line in lines if line)


def feedback_for_issues(issues: list[ValidationIssue]) -> str:
    return StructuredReviewFeedback().feedback_for_issues(issues)
