"""Build deterministic human review packages from analysis state."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    Confidence,
    Evidence,
    ExtractionStatus,
    Finding,
    FindingStatus,
    HumanResolutionStatus,
    HumanReviewItem,
    IssueType,
    Severity,
    ValidationIssue,
    Verdict,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.human_review.package import InterpretationOption, ReviewPackage

_MATERIAL_SEVERITIES = frozenset(
    {Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL}
)
_MATERIAL_ISSUE_TYPES = frozenset(
    {
        IssueType.CONTRADICTION,
        IssueType.AMBIGUITY,
        IssueType.UNSUPPORTED_CONCLUSION,
        IssueType.EXTRACTION_FAILURE,
        IssueType.OVERLOOKED_EXCEPTION,
        IssueType.UNSUPPORTED_INPUT,
    }
)


def _observe_preparation(item_count: int, review_ids: list[str]) -> None:
    try:
        from contract_analysis.observability import record_event
    except Exception:
        return
    try:
        record_event(
            "Human Review Package",
            {"review_item_count": item_count, "review_ids": review_ids},
        )
    except Exception:
        return


def _collect_evidence(state: Mapping[str, Any], finding_ids: list[str]) -> list[Evidence]:
    evidence: list[Evidence] = []
    seen: set[tuple[str, int, int, int]] = set()
    for fid in finding_ids:
        record = (state.get("findings") or {}).get(fid)
        if not record:
            continue
        finding = record.current
        for ev in (
            list(finding.evidence)
            + list(finding.related_evidence)
            + list(finding.conflicting_evidence)
        ):
            key = (ev.chunk_id, ev.page_number, ev.start_offset, ev.end_offset)
            if key not in seen:
                seen.add(key)
                evidence.append(ev)
    return evidence


def _sections_from_evidence(state: Mapping[str, Any], finding_ids: list[str]) -> list[str]:
    sections: set[str] = set()
    for fid in finding_ids:
        record = (state.get("findings") or {}).get(fid)
        if not record:
            continue
        finding = record.current
        for ev in (
            list(finding.evidence)
            + list(finding.related_evidence)
            + list(finding.conflicting_evidence)
        ):
            if ev.section_id:
                sections.add(ev.section_id)
        sections.update(finding.related_chunk_ids)
    return sorted(s for s in sections if s)


def _finding_context(
    state: Mapping[str, Any], finding_ids: list[str]
) -> tuple[list[str], list[str]]:
    alts: list[str] = []
    investigations: list[str] = []
    for fid in finding_ids:
        record = (state.get("findings") or {}).get(fid)
        if not record:
            continue
        alts.extend(record.current.alternative_interpretations)
        investigations.extend(record.current.missing_information)
    return list(dict.fromkeys(alts)), list(dict.fromkeys(investigations))


def _evidence_fingerprint(evidence: list[Evidence]) -> str:
    parts = [
        f"{ev.page_number}:{ev.start_offset}:{ev.end_offset}:{ev.exact_quote}"
        for ev in evidence
    ]
    return "|".join(sorted(parts))


def _all_finding_evidence(finding: Finding) -> list[Evidence]:
    seen: set[tuple[int, int, int, str]] = set()
    collected: list[Evidence] = []
    for ev in (
        list(finding.evidence)
        + list(finding.related_evidence)
        + list(finding.conflicting_evidence)
    ):
        key = (ev.page_number, ev.start_offset, ev.end_offset, ev.exact_quote)
        if key not in seen:
            seen.add(key)
            collected.append(ev)
    return collected


def _verdict_for(state: Mapping[str, Any], finding: Finding) -> Verdict | None:
    result = (state.get("verification_results") or {}).get(finding.finding_id)
    if result is not None:
        return result.verdict
    return finding.verification_status


def _is_minor_ambiguity(finding: Finding) -> bool:
    if finding.severity not in (Severity.NONE, Severity.LOW):
        return False
    if finding.conflicting_evidence:
        return False
    if len(finding.alternative_interpretations) >= 2 and finding.consequences.strip():
        return False
    return True


def _supported_risk_without_ambiguity(state: Mapping[str, Any], finding: Finding) -> bool:
    if finding.status != FindingStatus.RISK_IDENTIFIED:
        return False
    verdict = _verdict_for(state, finding)
    if verdict not in (Verdict.SUPPORTED, None):
        return False
    if finding.status == FindingStatus.AMBIGUOUS:
        return False
    if finding.conflicting_evidence:
        return False
    if finding.human_resolution == HumanResolutionStatus.PENDING:
        return False
    return True


def _finding_needs_human(state: Mapping[str, Any], finding: Finding) -> bool:
    if finding.human_resolution in (
        HumanResolutionStatus.ACCEPTED,
        HumanResolutionStatus.PROVIDED,
        HumanResolutionStatus.UNRESOLVED,
    ):
        return False
    if finding.human_resolution == HumanResolutionStatus.PENDING:
        return True
    if _supported_risk_without_ambiguity(state, finding):
        return False
    if finding.status == FindingStatus.AMBIGUOUS:
        return not _is_minor_ambiguity(finding)
    if finding.conflicting_evidence and finding.severity in _MATERIAL_SEVERITIES | {
        Severity.LOW
    }:
        if finding.severity == Severity.LOW and _is_minor_ambiguity(finding):
            return False
        return finding.severity != Severity.NONE
    verdict = _verdict_for(state, finding)
    if verdict == Verdict.AMBIGUOUS and finding.severity in _MATERIAL_SEVERITIES:
        return True
    if finding.status == FindingStatus.MISSING and finding.missing_information:
        return True
    if (
        finding.status == FindingStatus.UNVERIFIED
        and finding.severity in (Severity.HIGH, Severity.CRITICAL)
        and (finding.missing_information or not finding.evidence)
    ):
        return True
    return False


def _issue_needs_human(issue: ValidationIssue, state: Mapping[str, Any]) -> bool:
    if issue.issue_type in (
        IssueType.MISSING_RULE_EVALUATION,
        IssueType.MISSING_CHUNK_COVERAGE,
        IssueType.INVALID_APPLICABILITY,
        IssueType.BUDGET_EXHAUSTED,
        IssueType.INCOMPLETE_ANALYSIS,
    ):
        return False
    if issue.issue_type == IssueType.INVALID_CITATION:
        finding = None
        if issue.finding_id:
            record = (state.get("findings") or {}).get(issue.finding_id)
            finding = record.current if record else None
        if finding is None:
            return bool(issue.requires_human_review)
        return finding.severity in _MATERIAL_SEVERITIES or finding.status in (
            FindingStatus.AMBIGUOUS,
            FindingStatus.RISK_IDENTIFIED,
        )
    if issue.requires_human_review and issue.issue_type in _MATERIAL_ISSUE_TYPES:
        return True
    if issue.issue_type in (IssueType.CONTRADICTION, IssueType.AMBIGUITY):
        return True
    if issue.issue_type == IssueType.EXTRACTION_FAILURE:
        return True
    return False


def _extraction_uncertainty(state: Mapping[str, Any]) -> ReviewPackage | None:
    document = state.get("document")
    if document is None:
        return None
    unreadable = [
        page.page_number
        for page in document.pages
        if page.extraction_status == ExtractionStatus.UNREADABLE
    ]
    partial = [
        page.page_number
        for page in document.pages
        if page.extraction_status == ExtractionStatus.PARTIAL
    ]
    if not unreadable and not partial:
        return None
    pages = sorted(set(unreadable + partial))
    review_id = stable_id("review", "extraction", ",".join(str(p) for p in pages))
    explanation = (
        "Extraction is incomplete for one or more pages, so absence of a provision "
        "cannot be treated as established. "
        f"Unreadable pages: {unreadable or 'none'}. Partial pages: {partial or 'none'}."
    )
    question = (
        "Can you supply a readable copy of the affected pages, or confirm that the "
        "missing text is not material to this review?"
    )
    return ReviewPackage(
        review_id=review_id,
        related_finding_ids=[],
        related_rule_ids=[],
        issue_type=IssueType.EXTRACTION_FAILURE,
        title="Incomplete extraction limits definitive review",
        explanation=explanation,
        evidence=[],
        related_sections=[],
        page_numbers=pages,
        affected_parties=[],
        interpretations=[
            InterpretationOption(
                text="The unreadable or partial pages contain material terms.",
                consequences="Material obligations or risks on those pages remain unknown.",
            ),
            InterpretationOption(
                text="The unreadable or partial pages do not change the reviewed terms.",
                consequences="The current findings can stand if a readable copy confirms this.",
            ),
        ],
        additional_information=[
            "A readable copy of the affected pages or confirmation that they are immaterial."
        ],
        question=question,
        severity=Severity.HIGH if unreadable else Severity.MEDIUM,
        confidence=Confidence.LOW,
        resolution_status=HumanResolutionStatus.PENDING,
        investigations_performed=[
            "Flagged page-level extraction status from the parsed document."
        ],
        implications="Incomplete extraction restricts definitive absence claims.",
        recommended_action=question,
    )


def _interpretations_for_finding(finding: Finding) -> list[InterpretationOption]:
    options: list[InterpretationOption] = []
    if finding.status == FindingStatus.MISSING and finding.missing_information:
        return options
    supporting = list(finding.evidence) + list(finding.related_evidence)
    conflicting = list(finding.conflicting_evidence)
    texts = list(finding.alternative_interpretations)
    if not texts and finding.status == FindingStatus.AMBIGUOUS:
        texts = [
            finding.observation or finding.title,
            "A competing reading of the same contractual language remains open.",
        ]
    if not texts and finding.conflicting_evidence:
        texts = [
            "The first cited passage controls the obligation.",
            "The conflicting cited passage controls the obligation.",
        ]
    if not texts:
        texts = [finding.observation or finding.reasoning or finding.title]
    for index, text in enumerate(texts):
        if index == 0:
            evidence = supporting or conflicting
        elif conflicting:
            evidence = conflicting
        else:
            evidence = supporting
        consequences = finding.consequences or (
            f"Adopting this reading changes how '{finding.title}' is applied in practice."
        )
        options.append(
            InterpretationOption(text=text, evidence=list(evidence), consequences=consequences)
        )
    return options


def _question_for_finding(finding: Finding) -> str:
    if finding.status == FindingStatus.MISSING and finding.missing_information:
        return "Can you supply or clarify the missing information: " + "; ".join(finding.missing_information) + "?"
    if finding.recommended_action.strip():
        action = finding.recommended_action.strip()
        if "?" in action:
            return action
    sections = sorted(
        {
            ev.section_id
            for ev in _all_finding_evidence(finding)
            if ev.section_id
        }
    )
    section_text = ", ".join(sections) if sections else "the cited passages"
    return (
        f"Which interpretation of {section_text} has been authorized, or what "
        f"additional information resolves '{finding.title}'?"
    )


def _package_from_finding(state: Mapping[str, Any], finding: Finding) -> ReviewPackage:
    evidence = _all_finding_evidence(finding)
    pages = sorted({ev.page_number for ev in evidence})
    sections = sorted({ev.section_id for ev in evidence if ev.section_id})
    interpretations = _interpretations_for_finding(finding)
    additional = list(finding.missing_information)
    if finding.conflicting_evidence and not additional:
        additional.append(
            "An amendment, order-of-precedence clause, or written confirmation of which passage controls."
        )
    issue_type = (
        IssueType.MISSING_INFORMATION
        if finding.status == FindingStatus.MISSING and finding.missing_information
        else IssueType.CONTRADICTION
        if finding.conflicting_evidence
        else IssueType.AMBIGUITY
        if finding.status == FindingStatus.AMBIGUOUS
        else IssueType.UNSUPPORTED_CONCLUSION
        if finding.status == FindingStatus.UNVERIFIED
        else IssueType.AMBIGUITY
    )
    fingerprint = _evidence_fingerprint(evidence)
    review_id = stable_id(
        "review",
        issue_type.value,
        finding.finding_id,
        ",".join(sorted(finding.rule_ids or [finding.rule_id])),
        fingerprint,
    )
    explanation = finding.reasoning or finding.observation
    if finding.conflicting_evidence:
        explanation = (
            f"{explanation} Cited passages conflict and the supplied contract does not "
            "establish which reading controls."
        )
    return ReviewPackage(
        review_id=review_id,
        related_finding_ids=[finding.finding_id],
        related_rule_ids=sorted(set(finding.rule_ids or [finding.rule_id])),
        issue_type=issue_type,
        title=finding.title,
        explanation=explanation,
        evidence=evidence,
        related_sections=sections,
        page_numbers=pages,
        affected_parties=list(finding.affected_parties),
        interpretations=interpretations,
        additional_information=additional,
        question=_question_for_finding(finding),
        severity=finding.severity if finding.severity != Severity.NONE else Severity.MEDIUM,
        confidence=finding.confidence,
        resolution_status=HumanResolutionStatus.PENDING,
        investigations_performed=[
            f"Checked {len(evidence)} source citation(s) for finding {finding.finding_id}." if evidence else "No grounded source citation was available."
        ],
        implications=finding.consequences or finding.observation,
        recommended_action=_question_for_finding(finding),
    )


def _package_from_issue(state: Mapping[str, Any], issue: ValidationIssue) -> ReviewPackage:
    finding_ids = [issue.finding_id] if issue.finding_id else []
    finding = None
    if issue.finding_id:
        record = (state.get("findings") or {}).get(issue.finding_id)
        finding = record.current if record else None
    if finding is not None:
        package = _package_from_finding(state, finding)
        package.issue_type = issue.issue_type
        package.explanation = f"{issue.explanation} {package.explanation}".strip()
        if issue.suggested_followup:
            package.additional_information = list(
                dict.fromkeys(package.additional_information + [issue.suggested_followup])
            )
        if issue.rule_id:
            package.related_rule_ids = sorted(set(package.related_rule_ids + [issue.rule_id]))
        return package
    evidence = _collect_evidence(state, finding_ids)
    fingerprint = _evidence_fingerprint(evidence)
    review_id = stable_id(
        "review",
        issue.issue_type.value,
        ",".join(sorted(finding_ids)),
        issue.rule_id or "",
        fingerprint or issue.issue_id,
    )
    question = issue.suggested_followup or (
        "What information or authorized interpretation resolves this unresolved review issue?"
    )
    return ReviewPackage(
        review_id=review_id,
        related_finding_ids=finding_ids,
        related_rule_ids=[issue.rule_id] if issue.rule_id else [],
        issue_type=issue.issue_type,
        title=f"Unresolved {issue.issue_type.value.lower().replace('_', ' ')}",
        explanation=issue.explanation,
        evidence=evidence,
        related_sections=_sections_from_evidence(state, finding_ids),
        page_numbers=sorted({ev.page_number for ev in evidence}),
        affected_parties=[],
        interpretations=[
            InterpretationOption(
                text="The currently recorded reading is authorized.",
                evidence=list(evidence),
                consequences="The related findings can be treated as resolved on that reading.",
            ),
            InterpretationOption(
                text="A different reading or missing document controls.",
                evidence=list(evidence),
                consequences="Related findings must be revised after the missing information is supplied.",
            ),
        ],
        additional_information=[issue.suggested_followup] if issue.suggested_followup else [],
        question=question if "?" in question else f"{question}?",
        severity=Severity.MEDIUM,
        confidence=Confidence.LOW,
        resolution_status=HumanResolutionStatus.PENDING,
        investigations_performed=[issue.explanation],
        implications="The unresolved issue may affect material conclusions.",
        recommended_action=question,
    )


def _cluster_packages(packages: list[ReviewPackage]) -> list[ReviewPackage]:
    if not packages:
        return []
    parent = list(range(len(packages)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    finding_index: dict[str, int] = {}
    evidence_index: dict[tuple[int, int, int], int] = {}
    section_issue_index: dict[tuple[str, str], int] = {}

    for i, package in enumerate(packages):
        for fid in package.related_finding_ids:
            if fid in finding_index:
                union(i, finding_index[fid])
            else:
                finding_index[fid] = i
        for ev in package.evidence:
            key = (ev.page_number, ev.start_offset, ev.end_offset)
            if key in evidence_index:
                union(i, evidence_index[key])
            else:
                evidence_index[key] = i
        if package.issue_type in (IssueType.CONTRADICTION, IssueType.AMBIGUITY):
            for section in package.related_sections:
                skey = (package.issue_type.value, section)
                if skey in section_issue_index:
                    union(i, section_issue_index[skey])
                else:
                    section_issue_index[skey] = i
        # Generic missing-information or follow-up text is not evidence of a
        # shared ambiguity. Two unrelated clauses may get identical guidance.
        # Group only by a shared finding, cited span, or relevant section.

    groups: dict[int, list[ReviewPackage]] = defaultdict(list)
    for i, package in enumerate(packages):
        groups[find(i)].append(package)
    return [_merge_packages(group) for group in groups.values()]


def _merge_packages(group: list[ReviewPackage]) -> ReviewPackage:
    group = sorted(group, key=lambda p: p.review_id)
    primary = group[0]
    if len(group) == 1:
        return primary
    finding_ids = sorted({fid for p in group for fid in p.related_finding_ids})
    rule_ids = sorted({rid for p in group for rid in p.related_rule_ids})
    evidence: list[Evidence] = []
    seen: set[tuple[int, int, int, str]] = set()
    for package in group:
        for ev in package.evidence:
            key = (ev.page_number, ev.start_offset, ev.end_offset, ev.exact_quote)
            if key not in seen:
                seen.add(key)
                evidence.append(ev)
    interpretations: list[InterpretationOption] = []
    seen_text: set[str] = set()
    for package in group:
        for option in package.interpretations:
            if option.text not in seen_text:
                seen_text.add(option.text)
                interpretations.append(option)
    additional = list(
        dict.fromkeys(info for p in group for info in p.additional_information)
    )
    parties = list(dict.fromkeys(party for p in group for party in p.affected_parties))
    sections = sorted({s for p in group for s in p.related_sections})
    pages = sorted({n for p in group for n in p.page_numbers})
    severity = max(group, key=lambda p: _severity_rank(p.severity)).severity
    explanations = list(dict.fromkeys(p.explanation for p in group if p.explanation))
    fingerprint = _evidence_fingerprint(evidence)
    issue_type = primary.issue_type
    if any(p.issue_type == IssueType.CONTRADICTION for p in group):
        issue_type = IssueType.CONTRADICTION
    review_id = stable_id(
        "review",
        issue_type.value,
        ",".join(finding_ids),
        ",".join(rule_ids),
        fingerprint,
    )
    question = primary.question
    if len(interpretations) >= 2:
        question = (
            "Which interpretation has been authorized for this shared uncertainty, "
            "or what amendment, precedence instruction, or other information resolves it?"
        )
    return ReviewPackage(
        review_id=review_id,
        related_finding_ids=finding_ids,
        related_rule_ids=rule_ids,
        issue_type=issue_type,
        title=primary.title
        if len(group) == 1
        else f"Related unresolved issue: {primary.title}",
        explanation=" ".join(explanations),
        evidence=evidence,
        related_sections=sections,
        page_numbers=pages,
        affected_parties=parties,
        interpretations=interpretations,
        additional_information=additional,
        question=question,
        severity=severity,
        confidence=primary.confidence,
        resolution_status=HumanResolutionStatus.PENDING,
        investigations_performed=list(
            dict.fromkeys(step for p in group for step in p.investigations_performed)
        ),
        implications=" ".join(
            dict.fromkeys(p.implications for p in group if p.implications)
        ),
        recommended_action=question,
    )


def _severity_rank(severity: Severity) -> int:
    return {
        Severity.NONE: 0,
        Severity.LOW: 1,
        Severity.MEDIUM: 2,
        Severity.HIGH: 3,
        Severity.CRITICAL: 4,
    }[severity]


def _decision_covers_same_issue(
    item: HumanReviewItem,
    decided_item: HumanReviewItem | None,
) -> bool:
    if decided_item is None:
        return True
    return _evidence_fingerprint(item.evidence) == _evidence_fingerprint(
        decided_item.evidence
    )


def _prepare_review_state_items(state: ReviewState) -> list[HumanReviewItem]:
    from contract_analysis.validation.escalation import evaluate_escalation, criterion_review_id, policy_review_id

    packages: list[ReviewPackage] = []
    escalation = evaluate_escalation(state)
    findings = state.get("findings") or {}
    if escalation.required:
        related = set(escalation.related_finding_ids)
        for record in findings.values():
            finding = record.current
            if finding.retracted:
                continue
            if finding.finding_id in related:
                if finding.human_resolution in (
                    HumanResolutionStatus.ACCEPTED,
                    HumanResolutionStatus.PROVIDED,
                    HumanResolutionStatus.UNRESOLVED,
                ):
                    continue
                packages.append(_package_from_finding(state, finding))
        if not packages:
            for finding_id in escalation.related_finding_ids:
                record = findings.get(finding_id)
                if record is not None:
                    packages.append(_package_from_finding(state, record.current))

    clustered = _cluster_packages(packages)
    items = [package.to_review_item() for package in clustered]
    # Criterion-only and policy-only escalations are first-class interrupt items.
    # They must not disappear just because no finding was produced.
    if escalation.required:
        for cid in escalation.related_criterion_ids:
            assessment = (state.get("criterion_assessments") or {}).get(cid)
            if assessment is None or assessment.applicability.value != "UNKNOWN":
                continue
            if assessment.materiality.value != "MATERIAL":
                continue
            question = f"What business information determines whether {cid} applies?"
            items.append(HumanReviewItem(
                review_id=criterion_review_id(state, cid),
                related_criterion_ids=[cid], related_rule_ids=[assessment.rule_id],
                issue_type=IssueType.AMBIGUITY, title=f"Unresolved applicability: {cid}",
                explanation=f"{assessment.criterion_text}\n{assessment.reasoning or assessment.explanation}".strip(),
                evidence=list(assessment.supporting_evidence),
                investigations_performed=[f"severity:{(assessment.severity or Severity.MEDIUM).value}",
                                         f"question:{question}",
                                         *[f"additional:{info}" for info in assessment.missing_information]],
                recommended_action=question,
                implications="The relevant criterion remains incomplete until the required context is established.",
            ))
        for policy in state.get("company_policies") or []:
            if policy.policy_id not in escalation.related_policy_ids:
                continue
            question = f"Does the reviewer approve proceeding under company policy {policy.policy_id}?"
            items.append(HumanReviewItem(
                review_id=policy_review_id(state, policy.policy_id),
                related_policy_ids=[policy.policy_id],
                issue_type=IssueType.AMBIGUITY,
                title=f"Company approval: {policy.name}",
                explanation=policy.applicability_guidance,
                alternative_interpretations=[f"Approve proceeding under company policy {policy.policy_id}."],
                investigations_performed=[f"severity:{policy.severity_if_unmet.value}", f"question:{question}"],
                recommended_action=question,
                implications="Leaving this approval unresolved does not waive the company policy.",
            ))

    existing_items = state.get("human_review_items") or {}
    decisions = state.get("human_decisions") or {}
    pending: list[HumanReviewItem] = []
    for item in items:
        decision = decisions.get(item.review_id)
        if decision is None:
            # A prior item with the same findings may have been decided under an
            # older id. Reopen only when the cited evidence materially changed.
            prior = _matching_decided_item(item, existing_items, decisions)
            if prior is not None and _decision_covers_same_issue(item, prior):
                continue
            pending.append(item)
            continue
        prior_item = existing_items.get(item.review_id)
        if prior_item is not None and not _decision_covers_same_issue(item, prior_item):
            pending.append(item)
    pending.sort(key=lambda i: i.review_id)
    return pending


def _matching_decided_item(
    item: HumanReviewItem,
    existing_items: Mapping[str, HumanReviewItem],
    decisions: Mapping[str, Any],
) -> HumanReviewItem | None:
    item_findings = set(item.related_finding_ids)
    for review_id, decision in decisions.items():
        prior = existing_items.get(review_id)
        if prior is None:
            continue
        if item_findings and item_findings == set(prior.related_finding_ids):
            return prior
        if (
            not item_findings
            and prior.issue_type == item.issue_type
            and prior.title == item.title
        ):
            return prior
    return None


def prepare_review_items(
    state: ReviewState,
) -> list[HumanReviewItem]:
    """Deterministic, idempotent human review package construction."""
    items = _prepare_review_state_items(state)
    _observe_preparation(len(items), [item.review_id for item in items])
    return items


def pending_review_items(
    state: ReviewState,
) -> list[HumanReviewItem]:
    """Return review items that still require a human decision."""
    prepared = prepare_review_items(state)
    decided = set((state.get("human_decisions") or {}).keys())
    stored = list((state.get("human_review_items") or {}).values())
    pending_ids = {item.review_id for item in prepared if item.review_id not in decided}
    extras = [
        item
        for item in stored
        if item.review_id not in decided and item.review_id not in pending_ids
    ]
    combined = [item for item in prepared if item.review_id not in decided] + extras
    combined.sort(key=lambda i: i.review_id)
    return combined


def resolved_review_items(
    state: ReviewState,
) -> list[HumanReviewItem]:
    """Return stored review items that already have a recorded decision."""
    decided = set((state.get("human_decisions") or {}).keys())
    stored = [
        item
        for item in (state.get("human_review_items") or {}).values()
        if item.review_id in decided
    ]
    stored.sort(key=lambda i: i.review_id)
    return stored
