from __future__ import annotations

from contract_analysis.core.models import IssueType, ValidationIssue
from contract_analysis.core.ids import stable_id
from tests.validation.conftest import base_state, make_finding, record_for


def ambiguous_state():
    from contract_analysis.core.models import FindingStatus

    finding = make_finding("f_amb", status=FindingStatus.AMBIGUOUS)
    finding = finding.model_copy(
        update={
            "alternative_interpretations": [
                "Notice may be emailed only.",
                "Notice must be sent by certified mail.",
            ],
            "recommended_action": "Confirm notice delivery requirements.",
        }
    )
    issue = ValidationIssue(
        issue_id=stable_id("issue", "amb"),
        finding_id="f_amb",
        rule_id=finding.rule_id,
        issue_type=IssueType.CONTRADICTION,
        explanation="Conflicting notice clauses detected in fictional text.",
        requires_human_review=True,
        suggested_followup="Present both clauses to the reviewer.",
    )
    state = base_state(
        findings={"f_amb": record_for(finding)},
        validation_issues={issue.issue_id: issue},
    )
    return state, finding, issue