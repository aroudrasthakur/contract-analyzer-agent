"""Finding construction, evidence resolution, and rule coverage."""

from __future__ import annotations

from contract_analysis.agents.schemas import EvidenceDraft, FindingDraft
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    Document,
    Evidence,
    Finding,
    FindingStatus,
    ReviewRule,
    Severity,
    SpecialistRole,
)


def locate_quote_offsets(
    document: Document,
    *,
    page_number: int,
    exact_quote: str,
) -> tuple[int, int] | None:
    if page_number < 1 or page_number > document.page_count:
        return None
    page_text = document.pages[page_number - 1].text
    idx = page_text.find(exact_quote)
    if idx < 0:
        return None
    return idx, idx + len(exact_quote)


def evidence_from_draft(
    draft: EvidenceDraft,
    document: Document,
) -> Evidence | None:
    offsets = locate_quote_offsets(
        document,
        page_number=draft.page_number,
        exact_quote=draft.exact_quote,
    )
    if offsets is None:
        return None
    start, end = offsets
    return Evidence(
        document_id=document.document_id,
        chunk_id=draft.chunk_id,
        section_id=draft.section_id,
        page_number=draft.page_number,
        exact_quote=draft.exact_quote,
        start_offset=start,
        end_offset=end,
    )


def finding_from_draft(
    draft: FindingDraft,
    *,
    task_id: str,
    agent_role: SpecialistRole,
    document: Document,
) -> Finding:
    evidence: list[Evidence] = []
    for item in draft.evidence:
        resolved = evidence_from_draft(item, document)
        if resolved is not None:
            evidence.append(resolved)
    finding_id = stable_id("finding", task_id, draft.rule_id, draft.title)
    status = draft.status
    severity = draft.severity
    if status == FindingStatus.RISK_IDENTIFIED and not evidence:
        status = FindingStatus.UNVERIFIED
        severity = Severity.LOW
    if status == FindingStatus.RISK_IDENTIFIED and severity == Severity.NONE:
        severity = Severity.MEDIUM
    if status in (
        FindingStatus.CLEAR,
        FindingStatus.NOT_APPLICABLE,
        FindingStatus.MISSING,
    ) and severity not in (Severity.NONE, Severity.LOW):
        severity = Severity.LOW
    return Finding(
        finding_id=finding_id,
        task_id=task_id,
        agent_role=agent_role,
        rule_id=draft.rule_id,
        title=draft.title,
        observation=draft.observation,
        status=status,
        severity=severity,
        reasoning=draft.reasoning,
        evidence=evidence,
        related_chunk_ids=list(draft.related_chunk_ids),
        missing_information=list(draft.missing_information),
        alternative_interpretations=list(draft.alternative_interpretations),
        recommended_action=draft.recommended_action,
    )


def missing_rule_finding(
    *,
    task_id: str,
    agent_role: SpecialistRole,
    rule: ReviewRule,
) -> Finding:
    """Explicit failure record when the model omits a rule."""
    return Finding(
        finding_id=stable_id("finding", task_id, rule.rule_id, "missing_evaluation"),
        task_id=task_id,
        agent_role=agent_role,
        rule_id=rule.rule_id,
        title=f"No structured evaluation for {rule.rule_id}",
        observation=(
            f"The specialist did not return a finding for assigned rule {rule.rule_id} "
            f"({rule.name})."
        ),
        status=FindingStatus.UNVERIFIED,
        severity=Severity.LOW,
        reasoning=(
            "Every assigned rule must produce at least one finding or an explicit failure "
            "record. The structured output omitted this rule."
        ),
        evidence=[],
        missing_information=[f"Evaluation against criteria for {rule.rule_id}"],
    )


def ensure_rule_coverage(
    findings: list[Finding],
    *,
    assigned_rules: list[ReviewRule],
    task_id: str,
    agent_role: SpecialistRole,
) -> list[Finding]:
    covered = {f.rule_id for f in findings}
    result = list(findings)
    for rule in assigned_rules:
        if rule.rule_id not in covered:
            result.append(
                missing_rule_finding(
                    task_id=task_id,
                    agent_role=agent_role,
                    rule=rule,
                )
            )
            covered.add(rule.rule_id)
    return result


def select_rules(
    review_rules: list[ReviewRule],
    rule_ids: list[str],
) -> list[ReviewRule]:
    by_id = {r.rule_id: r for r in review_rules}
    return [by_id[rid] for rid in rule_ids if rid in by_id]


def select_company_policies(
    policies: list | None,
    role: SpecialistRole,
) -> list:
    from contract_analysis.core.models import CompanyPolicy

    if not policies:
        return []
    selected: list[CompanyPolicy] = []
    for policy in policies:
        if policy.assigned_agent == role:
            selected.append(policy)
    return selected


def select_initial_chunks(
    all_chunks: list,
    chunk_ids: list[str],
) -> list:
    by_id = {c.chunk_id: c for c in all_chunks}
    return [by_id[cid] for cid in chunk_ids if cid in by_id]


def prior_findings_from_state(
    findings: dict[str, object],
    previous_finding_ids: list[str],
) -> list[Finding]:
    from contract_analysis.core.models import FindingRecord

    result: list[Finding] = []
    for fid in previous_finding_ids:
        record = findings.get(fid)
        if isinstance(record, FindingRecord):
            result.append(record.current)
    return result