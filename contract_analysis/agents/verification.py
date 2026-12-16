"""Independent verification agent."""

from __future__ import annotations

from typing import Any

from contract_analysis.agents.loop import run_tool_loop
from contract_analysis.agents.prompts import compose_verification_messages
from contract_analysis.agents.runtime import AgentRuntime
from contract_analysis.agents.schemas import VerificationOutput
from contract_analysis.agents.tools import allowed_tools_for_verification, tool_schemas_for
from contract_analysis.core.models import (
    ClauseChunk,
    FindingRecord,
    ReviewRule,
    ValidationIssue,
    VerificationResult,
)
from contract_analysis.core.state import AnalysisState

_VERIFICATION_TASK_ID = "verification"
_STRUCTURED_OUTPUT_INSTRUCTION = (
    "Return a structured VerificationResult for the finding under review."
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
        structured = await runtime.invoke_structured(
            messages,
            VerificationOutput,
            task_id=_VERIFICATION_TASK_ID,
        )
        output = VerificationOutput.model_validate(structured)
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
                additional_evidence=output.additional_evidence,
                validation_issues=validation_issues,
            )
        )
    return results


def _related_chunks(
    finding,
    chunks_by_id: dict[str, ClauseChunk],
) -> list[ClauseChunk]:
    ids: list[str] = list(finding.related_chunk_ids)
    for ev in finding.evidence:
        if ev.chunk_id not in ids:
            ids.append(ev.chunk_id)
    return [chunks_by_id[cid] for cid in ids if cid in chunks_by_id]