"""Finding construction, evidence resolution, and rule coverage."""

from __future__ import annotations

import re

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


def _collapse_whitespace(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace runs to one space and map each kept character to the source."""
    out: list[str] = []
    origins: list[int] = []
    i = 0
    length = len(text)
    while i < length:
        if text[i].isspace():
            j = i + 1
            while j < length and text[j].isspace():
                j += 1
            if out and out[-1] != " ":
                out.append(" ")
                origins.append(i)
            i = j
            continue
        out.append(text[i])
        origins.append(i)
        i += 1
    return "".join(out), origins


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
    if idx >= 0:
        return idx, idx + len(exact_quote)
    collapsed_page, origins = _collapse_whitespace(page_text)
    collapsed_quote, _ = _collapse_whitespace(exact_quote.strip())
    collapsed_quote = collapsed_quote.strip()
    if not collapsed_quote:
        return None
    pos = collapsed_page.find(collapsed_quote)
    if pos < 0 or pos + len(collapsed_quote) > len(origins):
        return None
    start = origins[pos]
    end = origins[pos + len(collapsed_quote) - 1] + 1
    if end <= start:
        return None
    return start, end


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
    page_slice = document.pages[draft.page_number - 1].text[start:end]
    return Evidence(
        document_id=document.document_id,
        chunk_id=draft.chunk_id,
        section_id=draft.section_id,
        page_number=draft.page_number,
        exact_quote=page_slice,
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


_ABSENT_SECTION = re.compile(
    r"\b(?:Section|Article|Clause)\s+([0-9]+(?:\.[0-9]+)*)\b"
    r"[^.]{0,160}?\b(?:missing|not found|not present|does not exist|is absent|"
    r"cannot be found|not in the (?:supplied )?evidence|which is not found)\b",
    re.IGNORECASE,
)


def reconcile_false_section_absence(finding: Finding, chunks: list) -> Finding:
    """Downgrade absence claims when the named section was parsed into chunks."""
    claimed = {
        match.group(1)
        for match in _ABSENT_SECTION.finditer(f"{finding.title}. {finding.observation}")
    }
    if not claimed:
        return finding
    present = []
    seen: set[str] = set()
    for section_id in claimed:
        for chunk in chunks:
            chunk_section = getattr(chunk, "section_id", "")
            if chunk_section == section_id or chunk_section.startswith(f"{section_id}."):
                chunk_id = chunk.chunk_id
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    present.append(chunk)
    if not present:
        return finding
    labels = ", ".join(sorted({chunk.section_id for chunk in present}))
    note = (
        f"Parsed sections {labels} exist in the contract. "
        "The draft treated them as absent without citing them."
    )
    related = list(finding.related_chunk_ids)
    for chunk in present:
        if chunk.chunk_id not in related:
            related.append(chunk.chunk_id)
    status = finding.status
    severity = finding.severity
    if status in (
        FindingStatus.AMBIGUOUS,
        FindingStatus.MISSING,
        FindingStatus.RISK_IDENTIFIED,
        FindingStatus.NOT_APPLICABLE,
    ):
        status = FindingStatus.UNVERIFIED
        severity = Severity.LOW
    info = list(finding.missing_information)
    if note not in info:
        info.append(note)
    return finding.model_copy(
        update={
            "status": status,
            "severity": severity,
            "observation": f"{finding.observation.rstrip()} {note}",
            "related_chunk_ids": related,
            "missing_information": info,
        }
    )


def expand_with_cross_references(
    selected: list,
    all_chunks: list,
    *,
    limit: int = 16,
) -> list:
    """Add chunks targeted by cross-references on the chunks already in context."""
    by_section: dict[str, list] = {}
    for chunk in all_chunks:
        by_section.setdefault(chunk.section_id, []).append(chunk)
    seen = {chunk.chunk_id for chunk in selected}
    extra: list = []
    for chunk in selected:
        refs = list(getattr(chunk, "cross_references", []) or [])
        for ref in refs:
            candidates = list(by_section.get(ref, []))
            root = ref.split(".")[0]
            if root != ref:
                candidates.extend(by_section.get(root, []))
            for section_id, kids in by_section.items():
                if section_id == ref or section_id.startswith(f"{ref}."):
                    candidates.extend(kids)
            for target in candidates:
                if target.chunk_id in seen:
                    continue
                seen.add(target.chunk_id)
                extra.append(target)
                if len(extra) >= limit:
                    return [*selected, *extra]
    return [*selected, *extra]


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