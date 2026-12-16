"""Specialist agent entrypoint."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from contract_analysis.agents.findings import (
    ensure_rule_coverage,
    expand_with_cross_references,
    finding_from_draft,
    prior_findings_from_state,
    reconcile_false_section_absence,
    select_company_policies,
    select_initial_chunks,
    select_rules,
)
from contract_analysis.agents.loop import run_tool_loop
from contract_analysis.agents.prompts import compose_specialist_messages
from contract_analysis.agents.runtime import AgentRuntime
from contract_analysis.agents.schemas import SpecialistFindingsOutput
from contract_analysis.agents.tools import allowed_tools_for_role, tool_schemas_for
from contract_analysis.core.models import AnalysisTask, Finding
from contract_analysis.core.state import AnalysisState

_STRUCTURED_OUTPUT_INSTRUCTION = (
    "Return structured findings for every assigned review rule using the supplied schema. "
    "Include evidence drafts with exact quotes copied verbatim from the contract text."
)
_REPAIR_INSTRUCTION = (
    "Your previous structured output failed schema validation. "
    "Return a corrected response that satisfies the schema exactly "
    "(valid rule_id, status, severity enums; evidence with verbatim quotes)."
)


def _validation_detail(exc: ValidationError) -> str:
    errors = exc.errors()
    if not errors:
        return str(exc)
    first = errors[0]
    loc = ".".join(str(part) for part in first.get("loc", ()))
    msg = first.get("msg", "")
    tail = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
    return f"{loc}: {msg}{tail}" if loc else f"{msg}{tail}"


async def _invoke_specialist_structured(
    runtime: AgentRuntime,
    messages: list[dict[str, Any]],
    task_id: str,
) -> SpecialistFindingsOutput:
    structured = await runtime.invoke_structured(
        messages,
        SpecialistFindingsOutput,
        task_id=task_id,
    )
    try:
        return SpecialistFindingsOutput.model_validate(structured)
    except ValidationError as exc:
        repair_messages = [
            *messages,
            {
                "role": "user",
                "content": f"{_REPAIR_INSTRUCTION} Validation errors: {_validation_detail(exc)}",
            },
        ]
        repaired = await runtime.invoke_structured(
            repair_messages,
            SpecialistFindingsOutput,
            task_id=task_id,
        )
        return SpecialistFindingsOutput.model_validate(repaired)


async def analyze_task(
    task: AnalysisTask,
    state: AnalysisState,
    runtime: AgentRuntime,
) -> list[Finding]:
    """Run one specialist task and return validated findings without mutating state."""
    document = state["document"]
    all_chunks = state.get("clause_chunks") or []
    review_rules = state.get("review_rules") or []
    classification = state.get("classification")
    findings_state = state.get("findings") or {}

    assigned_rules = select_rules(review_rules, task.rule_ids)
    policies = select_company_policies(state.get("company_policies"), task.agent_role)
    initial_chunks = expand_with_cross_references(
        select_initial_chunks(all_chunks, task.initial_chunk_ids),
        all_chunks,
    )
    prior = prior_findings_from_state(findings_state, task.previous_finding_ids)

    allowed = allowed_tools_for_role(task.agent_role)
    schemas = tool_schemas_for(allowed)

    messages: list[dict[str, Any]] = compose_specialist_messages(
        role=task.agent_role,
        task=task,
        assigned_rules=assigned_rules,
        company_policies=policies,
        initial_chunks=initial_chunks,
        classification=classification,
        prior_findings=prior,
        validation_feedback=task.validation_feedback,
        budget_summary=runtime.budget_summary(),
        clause_chunks=all_chunks,
    )

    messages = await run_tool_loop(
        runtime,
        messages,
        allowed_tools=allowed,
        tool_schemas=schemas,
        task_id=task.task_id,
    )

    messages.append({"role": "user", "content": _STRUCTURED_OUTPUT_INSTRUCTION})
    output = await _invoke_specialist_structured(runtime, messages, task.task_id)

    built: list[Finding] = [
        reconcile_false_section_absence(
            finding_from_draft(
                draft,
                task_id=task.task_id,
                agent_role=task.agent_role,
                document=document,
            ),
            all_chunks,
        )
        for draft in output.findings
    ]

    return ensure_rule_coverage(
        built,
        assigned_rules=assigned_rules,
        task_id=task.task_id,
        agent_role=task.agent_role,
    )