"""Specialist agent entrypoint."""

from __future__ import annotations

from typing import Any

from contract_analysis.agents.findings import (
    ensure_rule_coverage,
    finding_from_draft,
    prior_findings_from_state,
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
    initial_chunks = select_initial_chunks(all_chunks, task.initial_chunk_ids)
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
    )

    messages = await run_tool_loop(
        runtime,
        messages,
        allowed_tools=allowed,
        tool_schemas=schemas,
        task_id=task.task_id,
    )

    messages.append({"role": "user", "content": _STRUCTURED_OUTPUT_INSTRUCTION})
    structured = await runtime.invoke_structured(
        messages,
        SpecialistFindingsOutput,
        task_id=task.task_id,
    )
    output = SpecialistFindingsOutput.model_validate(structured)

    built: list[Finding] = [
        finding_from_draft(
            draft,
            task_id=task.task_id,
            agent_role=task.agent_role,
            document=document,
        )
        for draft in output.findings
    ]

    return ensure_rule_coverage(
        built,
        assigned_rules=assigned_rules,
        task_id=task.task_id,
        agent_role=task.agent_role,
    )