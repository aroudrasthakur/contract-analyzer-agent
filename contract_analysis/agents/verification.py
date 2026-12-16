"""Independent verification agent."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from contract_analysis.agents.findings import evidence_from_draft
from contract_analysis.agents.loop import run_tool_loop
from contract_analysis.agents.prompts import compose_verification_messages
from contract_analysis.agents.runtime import AgentRuntime
from contract_analysis.agents.schemas import EvidenceDraft, VerificationEvidenceDraft, VerificationOutput
from contract_analysis.agents.tools import allowed_tools_for_verification, tool_schemas_for
from contract_analysis.core.models import (
    ClauseChunk,
    Evidence,
    FindingRecord,
    ReviewRule,
    ValidationIssue,
    VerificationResult,
)
from contract_analysis.core.state import AnalysisState

_VERIFICATION_TASK_ID = "verification"
_STRUCTURED_OUTPUT_INSTRUCTION = (
    "Return a structured VerificationResult for the finding under review. "
    "For additional evidence, supply page_number, section_id, chunk_id, and an exact_quote "
    "copied from the contract. Do not invent document ids or character offsets."
)
_REPAIR_INSTRUCTION = (
    "Your previous structured verification output failed schema validation. "
    "Return finding_id, verdict, explanation, and optional evidence quotes only. "
    "Do not include document hashes or character offsets."
)


async def verify_findings(
    state: AnalysisState,
    runtime: AgentRuntime,
) -> list[VerificationResult]:
    """Verify current findings independently; does not mutate graph state."""
    findings_map = state.get("findings") or {}
    review_rules = state.get("review_rules") or []
    all_chunks = state.get("clause_chunks") or []
    rules_by_id = {r.rule_id: r for r in review_rules}
    chunks_by_id = {c.chunk_id: c for c in all_chunks}

    results: list[VerificationResult] = []
    allowed = allowed_tools_for_verification()
    schemas = tool_schemas_for(allowed)

    records = sorted(
        findings_map.values(),
        key=lambda r: r.finding_id if isinstance(r, FindingRecord) else "",
    )

    for record in records:
        if not isinstance(record, FindingRecord):
            continue
        finding = record.current
        rule = rules_by_id.get(finding.rule_id)
        related = _related_chunks(finding, chunks_by_id)

        messages: list[dict[str, Any]] = compose_verification_messages(
            finding=finding,
            review_rule=rule,
            related_chunks=related,
            budget_summary=runtime.budget_summary(),
        )

        messages = await run_tool_loop(
            runtime,
            messages,
            allowed_tools=allowed,
            tool_schemas=schemas,
            task_id=_VERIFICATION_TASK_ID,
        )
        messages.append({"role": "user", "content": _STRUCTURED_OUTPUT_INSTRUCTION})
        try:
            output = await _invoke_verification_structured(runtime, messages)
        except (ValidationError, ValueError):
            continue
        if output.finding_id != finding.finding_id:
            output = output.model_copy(update={"finding_id": finding.finding_id})

        validation_issues = [
            ValidationIssue(
                issue_id=f"verify_{finding.finding_id}_{idx}",
                finding_id=finding.finding_id,
                rule_id=finding.rule_id,
                issue_type=issue.issue_type,
                explanation=issue.explanation,
                related_chunk_ids=issue.related_chunk_ids,
                suggested_followup=issue.suggested_followup,
                requires_human_review=issue.requires_human_review,
            )
            for idx, issue in enumerate(output.validation_issues)
        ]
        results.append(
            VerificationResult(
                finding_id=output.finding_id,
                verdict=output.verdict,
                explanation=output.explanation,
                additional_evidence=_resolve_additional_evidence(
                    output.additional_evidence,
                    state.get("document"),
                ),
                validation_issues=validation_issues,
            )
        )
    return results


async def _invoke_verification_structured(
    runtime: AgentRuntime,
    messages: list[dict[str, Any]],
) -> VerificationOutput:
    structured = await runtime.invoke_structured(
        messages,
        VerificationOutput,
        task_id=_VERIFICATION_TASK_ID,
    )
    try:
        return VerificationOutput.model_validate(structured)
    except ValidationError:
        repaired = await runtime.invoke_structured(
            [
                *messages,
                {"role": "user", "content": _REPAIR_INSTRUCTION},
            ],
            VerificationOutput,
            task_id=_VERIFICATION_TASK_ID,
        )
        return VerificationOutput.model_validate(repaired)


def _resolve_additional_evidence(
    drafts: list[VerificationEvidenceDraft],
    document,
) -> list[Evidence]:
    if document is None:
        return []
    resolved: list[Evidence] = []
    for draft in drafts:
        if not draft.exact_quote.strip():
            continue
        evidence = evidence_from_draft(
            EvidenceDraft(
                chunk_id=draft.chunk_id or "unknown",
                section_id=draft.section_id,
                page_number=draft.page_number,
                exact_quote=draft.exact_quote,
            ),
            document,
        )
        if evidence is not None:
            resolved.append(evidence)
    return resolved


def _related_chunks(
    finding,
    chunks_by_id: dict[str, ClauseChunk],
) -> list[ClauseChunk]:
    ids: list[str] = list(finding.related_chunk_ids)
    for ev in finding.evidence:
        if ev.chunk_id not in ids:
            ids.append(ev.chunk_id)
    return [chunks_by_id[cid] for cid in ids if cid in chunks_by_id]