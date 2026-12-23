"""Hold unmatched findings for transparent human adjudication.

Additional findings are neither automatic true positives nor automatic false
positives. Optional provisional labels stay distinct from adjudicated ground
truth. This module does not call a model.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.evaluation.matching import FindingView, MatchResult, finding_view

ADJUDICATION_PENDING = "PENDING"
ADJUDICATION_SUPPORTED = "SUPPORTED"
ADJUDICATION_REJECTED = "REJECTED"
ADJUDICATION_INDETERMINATE = "INDETERMINATE"
ALLOWED_LABELS = {
    ADJUDICATION_PENDING,
    ADJUDICATION_SUPPORTED,
    ADJUDICATION_REJECTED,
    ADJUDICATION_INDETERMINATE,
}


class AdjudicationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_id: str
    kind: str
    finding_id: str = ""
    issue_id: str = ""
    status: str = ADJUDICATION_PENDING
    label_source: str = "unadjudicated"
    quotes: list[str] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)
    reported_status: str = ""
    notes: str = ""
    provisional: bool = False


class AdjudicationQueue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[AdjudicationItem] = Field(default_factory=list)
    pending_count: int = 0
    supported_additional_count: int = 0
    rejected_count: int = 0
    indeterminate_count: int = 0

    def refresh_counts(self) -> AdjudicationQueue:
        pending = supported = rejected = indeterminate = 0
        for item in self.items:
            if item.status == ADJUDICATION_PENDING:
                pending += 1
            elif item.status == ADJUDICATION_SUPPORTED:
                supported += 1
            elif item.status == ADJUDICATION_REJECTED:
                rejected += 1
            elif item.status == ADJUDICATION_INDETERMINATE:
                indeterminate += 1
        self.pending_count = pending
        self.supported_additional_count = supported
        self.rejected_count = rejected
        self.indeterminate_count = indeterminate
        return self


def build_adjudication_queue(
    match_result: MatchResult,
    findings: Sequence[Any],
    *,
    unmatched_issues: Sequence[str] | None = None,
) -> AdjudicationQueue:
    views = {
        (item.finding_id if isinstance(item, FindingView) else finding_view(item).finding_id): (
            item if isinstance(item, FindingView) else finding_view(item)
        )
        for item in findings
    }
    items: list[AdjudicationItem] = []
    for finding_id in match_result.unmatched_finding_ids:
        view = views.get(finding_id)
        items.append(
            AdjudicationItem(
                item_id=f"additional:{finding_id}",
                kind="additional_finding",
                finding_id=finding_id,
                quotes=list(view.quotes) if view else [],
                rule_ids=list(view.rule_ids) if view else [],
                reported_status=view.status if view else "",
                notes="Additional finding is held for adjudication and is not scored automatically.",
            )
        )
    for issue_id in unmatched_issues or match_result.unmatched_issue_ids:
        match = next((item for item in match_result.matches if item.issue_id == issue_id), None)
        if match and match.needs_adjudication:
            items.append(
                AdjudicationItem(
                    item_id=f"unmatchable:{issue_id}",
                    kind="unmatchable_expected_issue",
                    issue_id=issue_id,
                    notes=match.reason,
                )
            )
    queue = AdjudicationQueue(items=items)
    return queue.refresh_counts()


def apply_adjudication_labels(
    queue: AdjudicationQueue,
    labels: Mapping[str, Any],
    *,
    label_source: str = "human_adjudication",
) -> AdjudicationQueue:
    """Apply human labels. Provisional model labels must use label_source='provisional_llm'."""
    updated: list[AdjudicationItem] = []
    for item in queue.items:
        raw = labels.get(item.item_id) or labels.get(item.finding_id) or labels.get(item.issue_id)
        if raw is None:
            updated.append(item)
            continue
        if isinstance(raw, Mapping):
            status = str(raw.get("status") or raw.get("label") or ADJUDICATION_PENDING)
            notes = str(raw.get("notes") or item.notes)
            source = str(raw.get("label_source") or label_source)
        else:
            status = str(raw)
            notes = item.notes
            source = label_source
        if status not in ALLOWED_LABELS:
            raise ValueError(f"unsupported adjudication label {status!r}")
        provisional = source == "provisional_llm"
        updated.append(
            item.model_copy(
                update={
                    "status": status,
                    "notes": notes,
                    "label_source": source,
                    "provisional": provisional,
                }
            )
        )
    result = AdjudicationQueue(items=updated)
    return result.refresh_counts()
