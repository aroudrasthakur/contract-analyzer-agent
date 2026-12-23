"""Score evaluation runs under original and expanded policies separately."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.evaluation.adjudication import (
    ADJUDICATION_INDETERMINATE,
    ADJUDICATION_PENDING,
    ADJUDICATION_REJECTED,
    ADJUDICATION_SUPPORTED,
    AdjudicationQueue,
    apply_adjudication_labels,
    build_adjudication_queue,
)
from contract_analysis.evaluation.matching import (
    FindingView,
    MatchResult,
    collect_findings,
    finding_view,
    match_issues,
)
from contract_analysis.evaluation.policies import EvaluationPolicy, ExpectedIssue


class ScoreCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy_id: str
    policy_version: str
    expected_issue_count: int
    detected_issue_count: int
    reported_issue_count: int
    original_targeted_recall: float | None = None
    expanded_precision: float | None = None
    expanded_recall: float | None = None
    expanded_f1: float | None = None
    material_issue_detection: float | None = None
    exact_finding_classification: float | None = None
    genuine_ambiguity_detection: float | None = None
    final_ambiguity_classification_accuracy: float | None = None
    pre_human_classification_accuracy: float | None = None
    human_escalation_coverage: float | None = None
    severity_agreement: float | None = None
    party_identification_completeness: float | None = None
    citation_exactness: float | None = None
    verified_finding_coverage: float | None = None
    duplicate_finding_count: int = 0
    pending_adjudication_count: int = 0
    true_negatives_defined: bool = False
    scores_final: bool = True
    notes: list[str] = Field(default_factory=list)
    match_result: MatchResult | None = None
    adjudication: AdjudicationQueue | None = None


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _views_by_id(findings: Sequence[Any]) -> dict[str, FindingView]:
    views: dict[str, FindingView] = {}
    for item in findings:
        view = item if isinstance(item, FindingView) else finding_view(item)
        if view.finding_id:
            views[view.finding_id] = view
    return views


def _matched_view(match_result: MatchResult, issue_id: str, views: Mapping[str, FindingView]) -> FindingView | None:
    match = next((item for item in match_result.matches if item.issue_id == issue_id and item.matched), None)
    if match is None or not match.finding_ids:
        return None
    return views.get(match.finding_ids[0])


def score_run(
    *,
    policy: EvaluationPolicy,
    expected_issues: Sequence[ExpectedIssue | Mapping[str, Any]],
    final_findings: Sequence[Any],
    pre_human_findings: Sequence[Any] | None = None,
    human_review_items: Sequence[Any] | None = None,
    adjudication_labels: Mapping[str, Any] | None = None,
    reported_parties: Sequence[str] | None = None,
) -> ScoreCard:
    issues = [
        item if isinstance(item, ExpectedIssue) else ExpectedIssue.model_validate(item)
        for item in expected_issues
    ]
    final_views = collect_findings(list(final_findings))
    match_result = match_issues(issues, final_views)
    queue = build_adjudication_queue(match_result, final_views)
    if adjudication_labels:
        queue = apply_adjudication_labels(queue, adjudication_labels)
    views = _views_by_id(final_views)
    detected = sum(1 for item in match_result.matches if item.matched)
    material_expected = [item for item in issues if item.material]
    material_detected = sum(
        1
        for item in material_expected
        if any(match.issue_id == item.issue_id and match.matched for match in match_result.matches)
    )
    classified = 0
    classified_total = 0
    severity_hits = 0
    severity_total = 0
    ambiguity_expected = [item for item in issues if item.genuine_ambiguity or item.expected_status == "AMBIGUOUS"]
    ambiguity_detected = 0
    ambiguity_labeled = 0
    for issue in issues:
        view = _matched_view(match_result, issue.issue_id, views)
        if view is None:
            continue
        if issue.expected_status:
            classified_total += 1
            if view.status == issue.expected_status:
                classified += 1
        if issue.expected_severity:
            severity_total += 1
            if view.severity == issue.expected_severity:
                severity_hits += 1
        if issue in ambiguity_expected:
            ambiguity_detected += 1
            if view.status == "AMBIGUOUS":
                ambiguity_labeled += 1

    pre_human_accuracy = None
    if pre_human_findings is not None:
        pre_views = collect_findings(list(pre_human_findings))
        pre_match = match_issues(issues, pre_views)
        pre_by_id = _views_by_id(pre_views)
        pre_hits = 0
        pre_total = 0
        for issue in issues:
            if not issue.expected_status:
                continue
            pre_total += 1
            view = _matched_view(pre_match, issue.issue_id, pre_by_id)
            if view is not None and view.status == issue.expected_status:
                pre_hits += 1
        pre_human_accuracy = _rate(pre_hits, pre_total)

    escalation_needed = [item for item in issues if item.requires_human_review]
    review_items: list[Any]
    if isinstance(human_review_items, Mapping):
        review_items = list(human_review_items.values())
    else:
        review_items = list(human_review_items or [])
    escalated_ids = set()
    for raw in review_items:
        data = raw if isinstance(raw, Mapping) else getattr(raw, "model_dump", lambda **_: {})(mode="json")
        if not isinstance(data, Mapping):
            data = {}
        if "review_item" in data and isinstance(data["review_item"], Mapping):
            data = data["review_item"]
        for finding_id in data.get("related_finding_ids") or []:
            escalated_ids.add(str(finding_id))
    escalation_hits = 0
    for issue in escalation_needed:
        view = _matched_view(match_result, issue.issue_id, views)
        if view is not None and view.finding_id in escalated_ids:
            escalation_hits += 1

    citation_total = 0
    citation_exact = 0
    verified = 0
    for view in final_views:
        if view.citation_matches:
            citation_total += len(view.citation_matches)
            citation_exact += sum(1 for item in view.citation_matches if item == "EXACT")
        if view.verification_status in {"SUPPORTED", "PARTIALLY_SUPPORTED", "AMBIGUOUS", "UNSUPPORTED"}:
            verified += 1

    expected_parties = []
    for issue in issues:
        expected_parties.extend(issue.expected_parties)
    reported = [str(item) for item in (reported_parties or [])]
    if not reported:
        for view in final_views:
            reported.extend(view.affected_parties)
    party_hits = 0
    unique_expected_parties = list(dict.fromkeys(expected_parties))
    reported_folded = {item.casefold() for item in reported}
    for party in unique_expected_parties:
        if party.casefold() in reported_folded:
            party_hits += 1

    unique_reported = len(final_views) - len(match_result.duplicate_finding_ids)
    additional_supported = 0
    additional_rejected_or_indeterminate = 0
    pending_additional = 0
    for item in queue.items:
        if item.kind != "additional_finding":
            continue
        if item.status == ADJUDICATION_PENDING or item.provisional:
            pending_additional += 1
        elif item.status == ADJUDICATION_SUPPORTED:
            additional_supported += 1
        elif item.status in {ADJUDICATION_REJECTED, ADJUDICATION_INDETERMINATE}:
            additional_rejected_or_indeterminate += 1

    notes = [
        "Findings are matched by underlying issue and supporting quotations.",
        "Finding titles and generated finding IDs are not grading keys.",
        "One underlying issue is counted once even when several rule IDs apply.",
        "Additional findings are held for adjudication.",
        "True-negative issue counts are omitted because the candidate issue universe is not exhaustive.",
        "Human interpretation changes are scored separately from initial detection.",
    ]
    original_recall = _rate(detected, len(issues)) if policy.compute_recall else None
    expanded_precision = None
    expanded_recall = None
    expanded_f1 = None
    scores_final = pending_additional == 0 and not any(
        item.status == ADJUDICATION_PENDING for item in queue.items
    )
    if policy.policy_id == "original":
        original_recall = _rate(detected, len(issues))
        notes.append("Original policy reports targeted recall and does not treat unmatched extras as precision errors.")
    if policy.compute_precision:
        true_positives = detected + additional_supported
        scored_reported = unique_reported
        if pending_additional:
            notes.append("Expanded precision is provisional while additional findings remain unadjudicated.")
            expanded_recall = _rate(detected, len(issues))
        else:
            expanded_precision = _rate(true_positives, scored_reported)
            # Recall uses expected-issue detections. Later-accepted extras do not
            # increase recall unless they are added to the expected issue set.
            expanded_recall = _rate(detected, len(issues))
            expanded_f1 = _f1(expanded_precision, expanded_recall)
        if additional_rejected_or_indeterminate:
            notes.append("Rejected and indeterminate additional findings count as non-matches in strict precision.")

    return ScoreCard(
        policy_id=policy.policy_id,
        policy_version=policy.policy_version,
        expected_issue_count=len(issues),
        detected_issue_count=detected,
        reported_issue_count=unique_reported,
        original_targeted_recall=original_recall if policy.policy_id == "original" else None,
        expanded_precision=expanded_precision,
        expanded_recall=expanded_recall if policy.policy_id == "expanded" else None,
        expanded_f1=expanded_f1,
        material_issue_detection=_rate(material_detected, len(material_expected)),
        exact_finding_classification=_rate(classified, classified_total),
        genuine_ambiguity_detection=_rate(ambiguity_detected, len(ambiguity_expected)),
        final_ambiguity_classification_accuracy=_rate(ambiguity_labeled, len(ambiguity_expected)),
        pre_human_classification_accuracy=pre_human_accuracy,
        human_escalation_coverage=_rate(escalation_hits, len(escalation_needed)),
        severity_agreement=_rate(severity_hits, severity_total),
        party_identification_completeness=_rate(party_hits, len(unique_expected_parties)),
        citation_exactness=_rate(citation_exact, citation_total),
        verified_finding_coverage=_rate(verified, len(final_views)),
        duplicate_finding_count=len(match_result.duplicate_finding_ids),
        pending_adjudication_count=queue.pending_count,
        true_negatives_defined=False,
        scores_final=scores_final if policy.compute_precision else True,
        notes=notes,
        match_result=match_result,
        adjudication=queue,
    )
