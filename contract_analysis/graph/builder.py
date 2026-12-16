"""Compile and run the contract analysis LangGraph workflow."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from contract_analysis.agents.specialist import analyze_task
from contract_analysis.agents.verification import verify_findings
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisTask,
    ContractReport,
    SpecialistRole,
    TaskOutcome,
)
from contract_analysis.core.state import new_analysis_id
from contract_analysis.core.state import AnalysisState, initial_execution_budget, initial_state
from contract_analysis.graph.session import AnalysisSession
from contract_analysis.graph.tracing import (
    HUMAN_REVIEW_PHASE,
    INGESTION_PHASE,
    REPLAN_TRIGGER_NOTE,
    ROLE_SPAN_NAMES,
    SPECIALIST_PHASE,
    final_status,
    iteration_tags,
    root_metadata,
    tracer_from_config,
)
from contract_analysis.human_review import prepare_review_items, validate_human_decision
from contract_analysis.human_review.serialize import human_review_items_from_payloads, review_item_to_payload
from contract_analysis.ingestion import chunk_document, parse_pdf
from contract_analysis.observability.errors import categorize_error
from contract_analysis.observability.summaries import (
    budget_summary,
    chunking_summary,
    citation_summary,
    classification_summary,
    clause_tagging_summary,
    coverage_summary,
    decisions_summary,
    document_summary,
    findings_summary,
    issues_summary,
    plan_validation_failure_summary,
    report_summary,
    review_items_summary,
    revision_summary,
    risk_summary,
    rule_applicability_summary,
    task_generation_summary,
    verification_summary,
    waiting_seconds,
)
from contract_analysis.observability.tracer import (
    CONTINUATION_RUN_NAME,
    ROOT_RUN_NAME,
    Span,
    activate,
)
from contract_analysis.planning import create_fallback_plan, create_plan, replan, validate_plan
from contract_analysis.planning.repair import repair_plan
from contract_analysis.reporting import aggregate_risks, build_report
from contract_analysis.retrieval import build_indexes
from contract_analysis.rules.loader import load_general_rules
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.budget import VERIFICATION_TASK_ID
from contract_analysis.runtime.context import Runtime
from contract_analysis.runtime.errors import AnalysisTerminatedError, BudgetExhaustedError
from contract_analysis.validation import validate_citations, validate_rule_coverage
from contract_analysis.validation.coverage import compute_coverage_metrics

ROLE_NODE: dict[SpecialistRole, str] = {
    SpecialistRole.FINANCIAL: "financial_agent",
    SpecialistRole.OBLIGATIONS: "obligations_agent",
    SpecialistRole.LEGAL_RISK: "legal_risk_agent",
    SpecialistRole.LIFECYCLE: "lifecycle_agent",
    SpecialistRole.COMPLETENESS: "completeness_agent",
}

NODE_TO_ROLE = {value: key for key, value in ROLE_NODE.items()}


class WorkerTaskState(dict):
    """Send payload for specialist workers."""


def _cfg(config: RunnableConfig) -> dict[str, Any]:
    return config.get("configurable") or {}


def _adapter(config: RunnableConfig) -> RuntimeAdapter:
    return _cfg(config)["runtime_adapter"]


def _sync_runtime_budget(state: AnalysisState, adapter: RuntimeAdapter) -> None:
    """Align in-memory budget tracking with checkpointed ``execution_budget``."""
    budget = state.get("execution_budget")
    if budget is not None:
        adapter.runtime.restore_budget(budget)


def _sync_session(config: RunnableConfig, state: AnalysisState) -> AnalysisSession:
    session = AnalysisSession.from_state(state)
    adapter = _adapter(config)
    adapter.session = session
    configurable = _cfg(config)
    configurable["session"] = session
    return session


def _resolve_session(adapter: RuntimeAdapter, config: RunnableConfig) -> AnalysisSession:
    session = adapter.session
    if session is None:
        session = _cfg(config).get("session")
    if session is None:
        raise KeyError("session")
    return session


def _coerce_analysis_task(raw: Any) -> AnalysisTask:
    if isinstance(raw, AnalysisTask):
        task = raw
    else:
        task = AnalysisTask.model_validate(raw)
    role = task.agent_role
    if not isinstance(role, SpecialistRole):
        task = task.model_copy(update={"agent_role": SpecialistRole(str(role))})
    return task


def _format_worker_exception(exc: Exception) -> str:
    if isinstance(exc, KeyError):
        key = exc.args[0] if exc.args else "?"
        return f"KeyError({key!r})"
    from pydantic import ValidationError

    if isinstance(exc, ValidationError):
        errors = exc.errors()
        if errors:
            first = errors[0]
            loc = ".".join(str(part) for part in first.get("loc", ()))
            msg = first.get("msg", "")
            tail = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
            detail = f"{loc}: {msg}{tail}" if loc else f"{msg}{tail}"
            return f"ValidationError({detail})"
    return exc.__class__.__name__


def _worker_state(session: AnalysisSession, task: AnalysisTask) -> AnalysisState:
    return {
        "analysis_id": session.analysis_id,
        "document": session.document,
        "clause_chunks": session.clause_chunks,
        "review_rules": session.review_rules,
        "company_policies": session.company_policies,
        "classification": session.classification,
        "findings": session.findings,
        "chunk_tags": session.chunk_tags,
        "iteration": session.iteration,
        "task": task,  # type: ignore[typeddict-unknown-key]
    }  # type: ignore[return-value]


async def parse_document_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    _sync_runtime_budget(state, adapter)
    tracer = adapter.runtime.tracer
    ingestion = tracer.start_phase(INGESTION_PHASE, "Document Ingestion", metadata={"phase": "ingestion"})
    pdf_path = _cfg(config).get("pdf_path")
    if not pdf_path:
        tracer.end_phase(INGESTION_PHASE, error="missing_pdf_path", outputs={"ingestion_failed": True})
        return {
            "ingestion_failed": True,
            "errors": ["missing pdf_path in run configuration"],
        }
    adapter.runtime.logger.emit("node_started", component="parse_document")
    with tracer.span("PDF Parsing", parent=ingestion, inputs={"pdf_path": str(pdf_path)}) as span:
        try:
            document = parse_pdf(pdf_path)
        except Exception as exc:
            adapter.runtime.logger.emit(
                "node_failed",
                component="parse_document",
                error_category=exc.__class__.__name__,
            )
            from contract_analysis.core.ids import sha256_bytes

            category = categorize_error(exc)
            span.end(error=category, outputs={"outcome": "failed"})
            tracer.end_phase(INGESTION_PHASE, error=category, outputs={"ingestion_failed": True})
            path_blob = str(pdf_path).encode("utf-8")
            return {
                "ingestion_failed": True,
                "analysis_id": state.get("analysis_id")
                or stable_id("analysis", sha256_bytes(path_blob)),
                "errors": [f"pdf parse failed: {exc.__class__.__name__}"],
            }
        span.set_outputs(document_summary(document))
    tracer.root_span().add_metadata(
        {"document_id": document.document_id, "page_count": document.page_count}
    )
    analysis_id = state.get("analysis_id") or new_analysis_id(document.document_id)
    base = initial_state(
        document,
        analysis_id=analysis_id,
        review_rules=state.get("review_rules") or load_general_rules(),
        company_policies=state.get("company_policies"),
    )
    base["execution_budget"] = state.get("execution_budget") or initial_execution_budget()
    adapter.runtime.logger.emit("node_completed", component="parse_document")
    return {
        **base,
        "ingestion_failed": False,
    }


async def chunk_document_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="chunk_document")
    with tracer.span("Clause-Aware Chunking", parent=tracer.phase(INGESTION_PHASE)) as span:
        chunks = chunk_document(state["document"])
        span.set_outputs(chunking_summary(chunks))
    _sync_session(config, {**state, "clause_chunks": chunks})
    adapter.runtime.logger.emit(
        "node_completed",
        component="chunk_document",
        metadata={"chunk_count": len(chunks)},
    )
    return {"clause_chunks": chunks}


async def build_retrieval_indexes_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="build_retrieval_indexes")
    tags = state.get("chunk_tags") or {}
    with tracer.span(
        "Index Construction",
        parent=tracer.phase(INGESTION_PHASE),
        metadata={"chunk_count": len(state["clause_chunks"])},
    ) as span:
        service = await build_indexes(
            state["clause_chunks"],
            adapter.runtime,
            document=state["document"],
            chunk_tags=tags,
        )
        index_outputs = {
            "chunk_count": len(state["clause_chunks"]),
            "search_mode": service.mode,
            "semantic_degraded": bool(service.semantic_degraded),
        }
        span.set_outputs(index_outputs)
    tracer.end_phase(INGESTION_PHASE, outputs={"ingestion_failed": False, **index_outputs})
    adapter.set_retrieval(service)
    _cfg(config)["retrieval_service"] = service
    budget = adapter.runtime.snapshot_budget()
    adapter.runtime.logger.emit("node_completed", component="build_retrieval_indexes")
    return {"execution_budget": budget}


async def planning_agent_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    session = _sync_session(config, state)
    adapter.runtime.logger.emit("node_started", component="planning_agent")
    iteration = int(state.get("iteration", 0))
    validation_issues = list((state.get("validation_issues") or {}).values())
    use_replan = bool(state.get("plan")) and (
        iteration > 0 or bool(validation_issues)
    )
    trigger = tracer.take_note(REPLAN_TRIGGER_NOTE)
    if not use_replan:
        planning_mode = "initial"
    elif trigger == "plan_validation_failed":
        planning_mode = "plan_correction"
    else:
        planning_mode = "targeted_replan"
    span_inputs: dict[str, Any] = {"iteration": iteration, "planning_mode": planning_mode}
    if use_replan:
        span_inputs.update(
            {
                "replanning_trigger": trigger or "outstanding_validation_issues",
                "outstanding_issues": issues_summary(validation_issues),
                "retained_completed_task_ids": sorted(state.get("completed_task_ids") or []),
                "retained_finding_count": len(state.get("findings") or {}),
            }
        )
    with tracer.span(
        "Targeted Replanning" if use_replan else "Planning Agent",
        run_type="chain",
        inputs=span_inputs,
        metadata={
            "agent_role": "PLANNING",
            "task_id": "planning",
            "planning_mode": planning_mode,
            "iteration": iteration,
            "plan_correction_attempt": int(state.get("plan_correction_attempts", 0)),
        },
        tags=["planning", *iteration_tags(iteration)],
    ) as span:
        try:
            if use_replan and not state.get("ingestion_failed"):
                plan = await replan(state, adapter)
            else:
                plan = await create_plan(state, adapter)
        except Exception as exc:
            adapter.runtime.logger.emit(
                "node_failed",
                component="planning_agent",
                error_category=exc.__class__.__name__,
            )
            span.event(
                "Deterministic Fallback Plan",
                {"error_category": categorize_error(exc), "iteration": iteration},
                severity="WARNING",
            )
            plan = create_fallback_plan(
                state,
                iteration=iteration,
                reason=(
                    f"Planning node failed ({exc.__class__.__name__}); "
                    "using deterministic fallback plan."
                ),
            )
            _trace_plan_decisions(span, plan, state, replanned=use_replan, fallback=True)
            updates = {
                "plan": plan,
                "classification": plan.classification,
                "rule_assignments": {a.rule_id: a for a in plan.rule_assignments},
                "chunk_tags": {t.chunk_id: t for t in plan.chunk_tags},
                "iteration": plan.iteration,
                "errors": [f"planning failed: {exc.__class__.__name__}"],
                "execution_budget": adapter.runtime.snapshot_budget(),
            }
            session.apply_state_updates({**state, **updates})  # type: ignore[arg-type]
            return updates
        _trace_plan_decisions(span, plan, state, replanned=use_replan, fallback=False)
    updates = {
        "plan": plan,
        "classification": plan.classification,
        "rule_assignments": {a.rule_id: a for a in plan.rule_assignments},
        "chunk_tags": {t.chunk_id: t for t in plan.chunk_tags},
        "iteration": plan.iteration,
        "plan_validation_replan": False,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }
    adapter.runtime.logger.emit(
        "plan_generated",
        component="planning_agent",
        metadata={"task_count": len(plan.tasks), "iteration": plan.iteration},
    )
    session.apply_state_updates({**state, **updates})  # type: ignore[arg-type]
    return updates


def _trace_plan_decisions(
    span: Span, plan: Any, state: AnalysisState, *, replanned: bool, fallback: bool
) -> None:
    """Structured decision summaries (no model reasoning) as children of the planning span."""
    tracer = span.tracer
    chunks = list(state.get("clause_chunks") or [])
    rules = list(state.get("review_rules") or [])
    decisions = (
        ("Contract Classification", classification_summary(plan)),
        ("Rule Applicability", rule_applicability_summary(plan, rules)),
        ("Clause Tagging", clause_tagging_summary(plan, chunks)),
        ("Task Generation", task_generation_summary(plan.tasks)),
    )
    for name, summary in decisions:
        tracer.start_span(
            name, parent=span, metadata={"decision_summary": True}
        ).end(outputs=summary)
    selected = [task.task_id for task in plan.tasks]
    span.add_metadata({"plan_iteration": plan.iteration, "fallback_plan": fallback})
    span.set_outputs(
        {
            "plan_iteration": plan.iteration,
            "task_count": len(plan.tasks),
            "fallback_plan": fallback,
            "selected_task_ids": selected,
            "tasks_selected_for_additional_investigation": selected if replanned else [],
        }
    )


async def validate_plan_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="validate_plan")
    plan = state.get("plan")
    with tracer.span(
        "Plan Validation", tags=iteration_tags(int(state.get("iteration", 0)))
    ) as span:
        if plan is None:
            from contract_analysis.reporting.report import resolve_classification

            span.set_outputs({"decision": "missing_plan"})
            missing_state = {**state, "errors": [*state.get("errors", []), "missing plan"]}
            return {
                "errors": ["missing plan"],
                "investigation_complete": True,
                "classification": resolve_classification(missing_state),  # type: ignore[arg-type]
            }
        repaired = repair_plan(
            plan,
            state,
            include_rule_assignments=False,
            include_task_coverage=False,
        )
        if repaired != plan:
            adapter.runtime.logger.emit(
                "plan_auto_repaired",
                component="validate_plan",
                metadata={
                    "chunk_tag_count": len(repaired.chunk_tags),
                    "task_count": len(repaired.tasks),
                },
            )
            plan = repaired
        issues = validate_plan(plan, state)
        updates: dict = {
            "plan": plan,
            "chunk_tags": {t.chunk_id: t for t in plan.chunk_tags},
            "rule_assignments": {a.rule_id: a for a in plan.rule_assignments},
            "validation_issues": issues,
            "plan_correction_attempts": int(state.get("plan_correction_attempts", 0)),
            "plan_validation_replan": False,
        }
        decision = "dispatch_all"
        if issues:
            adapter.runtime.logger.emit(
                "plan_validation_failed",
                component="validate_plan",
                metadata={"issue_count": len(issues)},
            )
            span.event(
                "Plan Validation Failed",
                {"failures": plan_validation_failure_summary(issues)},
                severity="WARNING",
            )
            attempts = int(state.get("plan_correction_attempts", 0))
            if attempts < adapter.limits.max_replanning_rounds and adapter.planning_budget_available():
                updates["plan_correction_attempts"] = attempts + 1
                updates["pending_tasks"] = []
                updates["dispatch_batch_task_ids"] = []
                updates["plan_validation_replan"] = True
                decision = "replan_for_correction"
                tracer.note(REPLAN_TRIGGER_NOTE, "plan_validation_failed")
            else:
                valid_tasks = _filter_valid_tasks(plan.tasks, state, issues)
                updates["pending_tasks"] = valid_tasks
                updates["dispatch_batch_task_ids"] = [t.task_id for t in valid_tasks]
                decision = "dispatch_valid_subset"
        else:
            updates["pending_tasks"] = list(plan.tasks)
            updates["dispatch_batch_task_ids"] = [t.task_id for t in plan.tasks]
            for task in plan.tasks:
                adapter.runtime.logger.emit(
                    "task_dispatched",
                    component="validate_plan",
                    task_id=task.task_id,
                    metadata={"agent_role": task.agent_role.value},
                )
        span.set_outputs(
            {
                "plan_iteration": plan.iteration,
                "decision": decision,
                "validation_failure_count": len(issues),
                "validation_failures": plan_validation_failure_summary(issues),
                "dispatch_task_ids": [t.task_id for t in updates.get("pending_tasks") or []],
            }
        )
    updates["execution_budget"] = adapter.runtime.snapshot_budget()
    adapter.runtime.logger.emit("node_completed", component="validate_plan")
    return updates


def _filter_valid_tasks(tasks, state, issues):
    chunk_ids = {c.chunk_id for c in state.get("clause_chunks", [])}
    blocked = {
        issue.related_chunk_ids[0]
        for issue in issues
        if issue.related_chunk_ids and issue.issue_type.value.startswith("INVALID")
    }
    valid = []
    for task in tasks:
        if any(cid not in chunk_ids for cid in task.initial_chunk_ids):
            continue
        if task.agent_role not in ROLE_NODE:
            continue
        valid.append(task)
    _ = blocked
    return valid


def route_after_validate_plan(state: AnalysisState) -> Literal["planning_agent", "dispatch_tasks"]:
    if state.get("plan_validation_replan"):
        return "planning_agent"
    return "dispatch_tasks"


def dispatch_tasks_node(state: AnalysisState, config: RunnableConfig) -> dict:
    _sync_session(config, state)
    tracer = tracer_from_config(config)
    tasks = list(state.get("pending_tasks") or [])
    iteration = int(state.get("iteration", 0))
    with tracer.span("Dynamic Task Dispatcher", tags=iteration_tags(iteration)) as span:
        span.set_outputs(
            {
                "iteration": iteration,
                "dispatch_mechanism": "langgraph_send",
                **task_generation_summary(tasks),
            }
        )
    if tasks:
        tracer.end_phase(SPECIALIST_PHASE, status="superseded")
        tracer.start_phase(
            SPECIALIST_PHASE,
            "Parallel Specialist Execution",
            metadata={"iteration": iteration, "task_count": len(tasks)},
            tags=iteration_tags(iteration),
        )
    return {}


def route_dispatch(state: AnalysisState) -> list[Send] | Literal["aggregate_findings"]:
    tasks = state.get("pending_tasks") or []
    if not tasks:
        return "aggregate_findings"
    sends: list[Send] = []
    for task in tasks:
        node = ROLE_NODE[task.agent_role]
        sends.append(Send(node, {"task": task}))
    return sends


async def _specialist_worker(state: WorkerTaskState, config: RunnableConfig) -> dict:
    outcome = TaskOutcome.SUCCESS
    findings: list = []
    errors: list[str] = []
    task_id = "unknown"
    component = "specialist_agent"
    tracer = tracer_from_config(config)
    span: Span | None = None
    error_category: str | None = None
    try:
        task = _coerce_analysis_task(state["task"])
        task_id = task.task_id
        adapter = _adapter(config)
        session = _resolve_session(adapter, config)
        component = ROLE_NODE[task.agent_role]
        worker_slice = _worker_state(session, task)
        span = tracer.start_span(
            ROLE_SPAN_NAMES[task.agent_role],
            parent=tracer.phase(SPECIALIST_PHASE) or tracer.root_span(),
            inputs={"objective": task.objective},
            metadata={
                "analysis_id": session.analysis_id,
                "task_id": task.task_id,
                "agent_role": task.agent_role.value,
                "iteration": session.iteration,
                "rule_ids": list(task.rule_ids),
                "chunk_ids": list(task.initial_chunk_ids),
                "graph_node": component,
            },
            tags=["specialist", task.agent_role.value, *iteration_tags(session.iteration)],
        )
        adapter.runtime.logger.emit(
            "task_started",
            component=component,
            task_id=task.task_id,
            metadata={"agent_role": task.agent_role.value},
        )
        with activate(span):
            findings = await analyze_task(task, worker_slice, adapter)
        reviewed = list(task.initial_chunk_ids)
        for finding in findings:
            reviewed.extend(finding.related_chunk_ids)
            reviewed.extend(finding.reviewed_chunk_ids)
        task = task.model_copy(
            update={"reviewed_chunk_ids": sorted(set(reviewed))}
        )
    except (BudgetExhaustedError, AnalysisTerminatedError) as exc:
        outcome = TaskOutcome.BUDGET_EXHAUSTED
        error_category = categorize_error(exc)
        errors.append(f"task {task_id} budget exhausted")
    except Exception as exc:
        outcome = TaskOutcome.FAILED
        error_category = categorize_error(exc)
        errors.append(f"task {task_id} failed: {_format_worker_exception(exc)}")
    adapter = _adapter(config)
    if span is not None:
        span.end(
            outputs={"outcome": outcome.value, **findings_summary(findings)},
            error=error_category,
            status="success" if outcome == TaskOutcome.SUCCESS else outcome.value.lower(),
        )
    adapter.runtime.logger.emit(
        "task_completed" if outcome == TaskOutcome.SUCCESS else "task_failed",
        component=component,
        task_id=task_id,
        metadata={"outcome": outcome.value},
    )
    return {
        "findings": findings,
        "completed_task_ids": [task_id] if task_id != "unknown" else [],
        "task_outcomes": {task_id: outcome.value} if task_id != "unknown" else {},
        "errors": errors,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }


async def financial_agent_node(state: WorkerTaskState, config: RunnableConfig) -> dict:
    return await _specialist_worker(state, config)


async def obligations_agent_node(state: WorkerTaskState, config: RunnableConfig) -> dict:
    return await _specialist_worker(state, config)


async def legal_risk_agent_node(state: WorkerTaskState, config: RunnableConfig) -> dict:
    return await _specialist_worker(state, config)


async def lifecycle_agent_node(state: WorkerTaskState, config: RunnableConfig) -> dict:
    return await _specialist_worker(state, config)


async def completeness_agent_node(state: WorkerTaskState, config: RunnableConfig) -> dict:
    return await _specialist_worker(state, config)


async def aggregate_findings_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="aggregate_findings")
    batch = list(state.get("dispatch_batch_task_ids") or [])
    outcomes = dict(state.get("task_outcomes") or {})
    for task_id in batch:
        if task_id not in outcomes:
            outcomes[task_id] = TaskOutcome.CANCELLED.value
    batch_outcomes = {task_id: outcomes.get(task_id) for task_id in batch}
    tracer.end_phase(SPECIALIST_PHASE, outputs={"task_outcomes": batch_outcomes})
    with tracer.span(
        "Findings Aggregation", tags=iteration_tags(int(state.get("iteration", 0)))
    ) as span:
        current = [record.current for record in (state.get("findings") or {}).values()]
        span.set_outputs(
            {
                "batch_task_outcomes": batch_outcomes,
                **findings_summary(current),
                "revisions": revision_summary(state.get("findings") or {}),
            }
        )
    _sync_session(config, state)
    adapter.runtime.logger.emit("node_completed", component="aggregate_findings")
    return {"task_outcomes": outcomes, "execution_budget": adapter.runtime.snapshot_budget()}


async def validate_rule_coverage_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="validate_rule_coverage")
    with tracer.span(
        "Rule Coverage Validation", tags=iteration_tags(int(state.get("iteration", 0)))
    ) as span:
        issues = validate_rule_coverage(state)
        span.set_outputs(coverage_summary(compute_coverage_metrics(state), issues))
    adapter.runtime.logger.emit(
        "coverage_validation_failed" if issues else "node_completed",
        component="validate_rule_coverage",
        metadata={"issue_count": len(issues)},
    )
    merged = {i.issue_id: i for i in issues}
    return {
        "validation_issues": merged,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }


async def validate_citations_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="validate_citations")
    with tracer.span(
        "Citation Validation", tags=iteration_tags(int(state.get("iteration", 0)))
    ) as span:
        issues = validate_citations(state)
        current = [record.current for record in (state.get("findings") or {}).values()]
        span.set_outputs(citation_summary(current, issues))
    for issue in issues:
        if issue.issue_type.value == "INVALID_CITATION":
            adapter.runtime.logger.emit(
                "citation_validation_failed",
                component="validate_citations",
                metadata={"issue_id": issue.issue_id},
            )
    merged = dict(state.get("validation_issues") or {})
    for issue in issues:
        merged[issue.issue_id] = issue
    return {
        "validation_issues": merged,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }


async def verification_agent_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="verification_agent")
    iteration = int(state.get("iteration", 0))
    with tracer.span(
        "Verification Agent",
        metadata={
            "agent_role": "VERIFICATION",
            "task_id": VERIFICATION_TASK_ID,
            "iteration": iteration,
        },
        tags=["verification", *iteration_tags(iteration)],
    ) as span:
        try:
            adapter.runtime.budget.consume_verification_round()
        except BudgetExhaustedError:
            adapter.runtime.logger.emit("budget_exhausted", component="verification_agent")
            span.set_outputs({"decision": "verification_round_limit_reached"})
            return {
                "investigation_complete": True,
                "execution_budget": adapter.runtime.snapshot_budget(),
            }
        span.add_metadata({"verification_round": adapter.execution_budget.verification_rounds})
        try:
            if adapter.can_invoke_llm():
                results = await verify_findings(state, adapter)
            else:
                results = []
                span.set_outputs({"decision": "skipped_llm_budget_unavailable"})
        except Exception as exc:
            span.end(error=categorize_error(exc), outputs={"decision": "verification_failed"})
            return {
                "errors": [f"verification failed: {exc.__class__.__name__}"],
                "investigation_complete": True,
                "execution_budget": adapter.runtime.snapshot_budget(),
            }
        span.set_outputs(
            {
                **verification_summary(results),
                "revisions": revision_summary(state.get("findings") or {}),
            }
        )
    merged = {r.finding_id: r for r in results}
    adapter.runtime.logger.emit(
        "verification_completed",
        component="verification_agent",
        metadata={"result_count": len(results)},
    )
    signatures = [
        f"verify:{r.finding_id}:{r.verdict.value}" for r in results
    ]
    adapter.runtime.record_progress_signatures(signatures)
    return {
        "verification_results": merged,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }


async def evaluate_progress_and_budget_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="evaluate_progress_and_budget")
    iteration = int(state.get("iteration", 0))
    with tracer.span("Execution Budget Check", tags=iteration_tags(iteration)) as span:
        updates, decision, outstanding = _evaluate_progress(state, adapter)
        continue_investigation = not updates["investigation_complete"]
        span.set_outputs(
            {
                "decision": decision,
                "next_step": "targeted_replanning" if continue_investigation else "human_review",
                "outstanding_issue_count": len(outstanding),
                "outstanding_issues": issues_summary(outstanding),
                "budget": budget_summary(updates["execution_budget"], adapter.limits),
            }
        )
        if continue_investigation:
            tracer.note(REPLAN_TRIGGER_NOTE, "verification_follow_up")
            span.event(
                "Decision: Continue Investigation",
                {"reason": decision, "next_iteration": updates["iteration"]},
            )
        else:
            span.event(
                "Decision: Stop Investigation",
                {
                    "reason": decision,
                    "termination_reason": updates["execution_budget"].termination_reason,
                },
            )
    return updates


def _evaluate_progress(
    state: AnalysisState, adapter: RuntimeAdapter
) -> tuple[dict, str, list]:
    budget = adapter.runtime.budget
    if budget.is_terminated() or not adapter.can_invoke_llm():
        reason = "budget_terminated" if budget.is_terminated() else "llm_budget_unavailable"
        return (
            {
                "investigation_complete": True,
                "execution_budget": adapter.runtime.snapshot_budget(),
            },
            reason,
            [],
        )
    verification_issues = [
        i
        for i in (state.get("validation_issues") or {}).values()
        if i.requires_human_review or i.issue_type.value in {"AMBIGUITY", "CONTRADICTION", "UNSUPPORTED_CONCLUSION"}
    ]
    budget_snap = adapter.execution_budget
    limits = adapter.limits
    verification_exhausted = (
        budget_snap.verification_rounds >= limits.max_verification_rounds
    )
    replan_available = budget_snap.replanning_rounds < limits.max_replanning_rounds
    if verification_issues and verification_exhausted:
        return (
            {
                "investigation_complete": True,
                "execution_budget": adapter.runtime.snapshot_budget(),
            },
            "verification_rounds_exhausted",
            verification_issues,
        )
    if verification_issues and replan_available and adapter.planning_budget_available():
        signatures = [f"issue:{i.issue_id}" for i in verification_issues]
        progressed = adapter.runtime.record_progress_signatures(signatures)
        if not progressed:
            return (
                {
                    "investigation_complete": True,
                    "execution_budget": adapter.runtime.snapshot_budget(),
                },
                "no_progress",
                verification_issues,
            )
        return (
            {
                "investigation_complete": False,
                "iteration": int(state.get("iteration", 0)) + 1,
                "execution_budget": adapter.runtime.snapshot_budget(),
            },
            "outstanding_issues_with_budget_available",
            verification_issues,
        )
    reason = "replanning_unavailable" if verification_issues else "no_outstanding_issues"
    return (
        {
            "investigation_complete": True,
            "execution_budget": adapter.runtime.snapshot_budget(),
        },
        reason,
        verification_issues,
    )


def route_after_eval(state: AnalysisState) -> Literal["planning_agent", "prepare_human_review"]:
    if state.get("investigation_complete"):
        return "prepare_human_review"
    return "planning_agent"


async def prepare_human_review_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    tracer = adapter.runtime.tracer
    adapter.runtime.logger.emit("node_started", component="prepare_human_review")
    items = prepare_review_items(state)
    merged = {item.review_id: item for item in items}
    if merged:
        adapter.runtime.mark_human_judgment_required()
    budget = adapter.runtime.snapshot_budget()
    if merged and not _cfg(config).get("interactive", True):
        budget = adapter.runtime.pause_for_human_review()
    adapter.runtime.logger.emit(
        "human_review_requested" if merged else "node_completed",
        component="prepare_human_review",
        metadata={"item_count": len(merged)},
    )
    updates: dict[str, Any] = {
        "human_review_items": merged,
        "awaiting_human_review": bool(merged),
        "execution_budget": budget,
    }
    summary = review_items_summary(merged.values())
    if not merged:
        with tracer.span("Human Review", metadata={"human_review_required": False}) as span:
            span.set_outputs({"decision": "no_human_review_required", **summary})
        return updates
    requested_at = datetime.now(timezone.utc).isoformat()
    phase = tracer.start_phase(
        HUMAN_REVIEW_PHASE,
        "Human Review",
        metadata={"human_review_required": True, "review_ids": sorted(merged)},
        inputs=summary,
    )
    phase.event(
        "Decision: Request Human Review",
        {
            "review_item_count": len(merged),
            "review_ids": sorted(merged),
            "interrupt_requested_at": requested_at,
            "interactive": bool(_cfg(config).get("interactive", True)),
        },
    )
    previous = dict(state.get("observability_context") or {})
    previous.update(
        {
            "human_review_requested_at": requested_at,
            "human_review_item_count": len(merged),
            "human_review_requested_trace_id": phase.trace_id,
        }
    )
    updates["observability_context"] = previous
    return updates


def route_human_review(state: AnalysisState) -> Literal["human_review_interrupt", "aggregate_risks"]:
    if state.get("human_review_items"):
        return "human_review_interrupt"
    return "aggregate_risks"


async def human_review_interrupt_node(state: AnalysisState, config: RunnableConfig) -> dict:
    items = dict(state.get("human_review_items") or {})
    decisions = dict(state.get("human_decisions") or {})
    if not items:
        return {"awaiting_human_review": False}
    if decisions and all(rid in decisions for rid in items):
        return {"awaiting_human_review": False}
    adapter = _adapter(config)
    payloads = [review_item_to_payload(item, state) for item in items.values()]
    interactive = _cfg(config).get("interactive", True)
    if not interactive:
        budget = adapter.runtime.pause_for_human_review()
        interrupt({"review_packages": payloads, "non_interactive": True})
        return {"awaiting_human_review": True, "execution_budget": budget}
    adapter.runtime.pause_active_time()
    resume_value = interrupt({"review_packages": payloads})
    updates = _apply_resume_decisions(resume_value, state, items, adapter)
    updates["observability_context"] = _trace_human_review_resume(
        state, items, updates["human_decisions"], adapter, config
    )
    return updates


def _trace_human_review_resume(
    state: AnalysisState,
    items: dict,
    decisions: dict,
    adapter: RuntimeAdapter,
    config: RunnableConfig,
) -> dict[str, Any]:
    tracer = adapter.runtime.tracer
    previous = dict(state.get("observability_context") or {})
    resumed_at = datetime.now(timezone.utc)
    waited = waiting_seconds(previous.get("human_review_requested_at"), resumed_at)
    phase = tracer.phase(HUMAN_REVIEW_PHASE) or tracer.start_phase(
        HUMAN_REVIEW_PHASE,
        "Human Review",
        metadata={
            "human_review_required": True,
            "review_ids": sorted(items),
            "resumed_in_separate_process": True,
        },
        inputs=review_items_summary(items.values()),
    )
    decision_info = decisions_summary(decisions, items, content_mode=tracer.content_mode)
    resume_meta = {
        "analysis_id": state.get("analysis_id"),
        "thread_id": _cfg(config).get("thread_id"),
        "interrupt_requested_at": previous.get("human_review_requested_at"),
        "resumed_at": resumed_at.isoformat(),
        "waiting_seconds": waited,
        "waiting_counts_toward_active_time": False,
    }
    with tracer.span("Human Review Resume", parent=phase, metadata=resume_meta) as span:
        for decision in decisions.values():
            item = items.get(decision.review_id)
            span.event(
                "Human Decision Recorded",
                {
                    "review_id": decision.review_id,
                    "finding_ids": list(item.related_finding_ids) if item else [],
                    "decision_category": decision.decision_type.value,
                },
            )
        span.set_outputs({**resume_meta, **decision_info})
    tracer.end_phase(HUMAN_REVIEW_PHASE, outputs=decision_info)
    context = tracer.correlation_context(
        analysis_id=str(state.get("analysis_id") or ""),
        thread_id=str(_cfg(config).get("thread_id") or ""),
        previous=previous,
    )
    context.update(
        {
            "human_review_resumed_at": resumed_at.isoformat(),
            "human_review_waiting_seconds": waited,
        }
    )
    return context


def _apply_resume_decisions(resume_value, state, items, adapter):
    raw_decisions = resume_value
    if isinstance(resume_value, dict) and "decisions" in resume_value:
        raw_decisions = resume_value["decisions"]
    merged = dict(state.get("human_decisions") or {})
    if isinstance(raw_decisions, list):
        for entry in raw_decisions:
            review_id = entry.get("review_id")
            item = items.get(review_id)
            if item is None:
                continue
            decision = validate_human_decision(entry, item)
            merged[decision.review_id] = decision
    adapter.runtime.resume_after_human_review(adapter.runtime.snapshot_budget())
    return {
        "human_decisions": merged,
        "awaiting_human_review": False,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }


async def record_human_decisions_node(state: AnalysisState, config: RunnableConfig) -> dict:
    return {}


async def aggregate_risks_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    with adapter.runtime.tracer.span("Risk Aggregation") as span:
        aggregation = aggregate_risks(state)
        span.set_outputs(risk_summary(aggregation))
    adapter.runtime.logger.emit("node_completed", component="aggregate_risks")
    return {"execution_budget": adapter.runtime.snapshot_budget()}


async def generate_report_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    adapter.runtime.logger.emit("node_started", component="generate_report")
    with adapter.runtime.tracer.span("Final Report Generation") as span:
        report = _build_final_report(state, config, adapter)
        span.set_outputs(report_summary(report))
        _trace_report_decision(span, report)
    adapter.runtime.logger.emit(
        "report_generated",
        component="generate_report",
        status=report.overall_analysis_status.value,
    )
    adapter.runtime.logger.emit("analysis_completed", component="graph")
    return {"final_report": report, "execution_budget": adapter.runtime.snapshot_budget()}


def _build_final_report(
    state: AnalysisState, config: RunnableConfig, adapter: RuntimeAdapter
) -> ContractReport:
    if state.get("ingestion_failed"):
        from contract_analysis.core.models import (
            Confidence,
            ContractClassification,
            ContractType,
            OverallStatus,
        )

        classification = ContractClassification(
            primary_type=ContractType.UNKNOWN,
            confidence=Confidence.LOW,
            explanation="Ingestion failed before analysis.",
            evidence=[],
        )
        failed_state = dict(state)
        failed_state["classification"] = classification
        document = failed_state.get("document")
        if document is None:
            report = ContractReport(
                analysis_id=failed_state.get("analysis_id", ""),
                document_id="0" * 64,
                filename=str(_cfg(config).get("pdf_path", "unknown")),
                classification=classification,
                executive_summary="Analysis failed during document ingestion.",
                execution_metrics=adapter.runtime.snapshot_budget(),
                overall_analysis_status=OverallStatus.FAILED,
            )
        else:
            try:
                report = build_report(failed_state)  # type: ignore[arg-type]
            except ValueError:
                report = ContractReport(
                    analysis_id=failed_state.get("analysis_id", ""),
                    document_id=document.document_id,
                    filename=document.filename,
                    classification=classification,
                    executive_summary="Analysis failed during document ingestion.",
                    execution_metrics=adapter.runtime.snapshot_budget(),
                    overall_analysis_status=OverallStatus.FAILED,
                )
            else:
                report = report.model_copy(
                    update={"overall_analysis_status": OverallStatus.FAILED}
                )
    else:
        report = build_report(state)
    return report


def _trace_report_decision(span: Span, report: ContractReport) -> None:
    status = report.overall_analysis_status.value
    if status == "COMPLETE":
        return
    span.event(
        "Decision: Partial Report" if status != "FAILED" else "Decision: Failed Report",
        {
            "overall_analysis_status": status,
            "termination_reason": report.execution_metrics.termination_reason,
            "unresolved_finding_count": len(report.unresolved_findings),
        },
        severity="WARNING",
    )


def route_after_parse(state: AnalysisState) -> Literal["chunk_document", "generate_report"]:
    if state.get("ingestion_failed"):
        return "generate_report"
    return "chunk_document"


def compile_analysis_graph(checkpointer: AsyncSqliteSaver | None = None):
    graph = StateGraph(AnalysisState)
    graph.add_node("parse_document", parse_document_node)
    graph.add_node("chunk_document", chunk_document_node)
    graph.add_node("build_retrieval_indexes", build_retrieval_indexes_node)
    graph.add_node("planning_agent", planning_agent_node)
    graph.add_node("validate_plan", validate_plan_node)
    graph.add_node("dispatch_tasks", dispatch_tasks_node)
    graph.add_node("financial_agent", financial_agent_node)
    graph.add_node("obligations_agent", obligations_agent_node)
    graph.add_node("legal_risk_agent", legal_risk_agent_node)
    graph.add_node("lifecycle_agent", lifecycle_agent_node)
    graph.add_node("completeness_agent", completeness_agent_node)
    graph.add_node("aggregate_findings", aggregate_findings_node)
    graph.add_node("validate_rule_coverage", validate_rule_coverage_node)
    graph.add_node("validate_citations", validate_citations_node)
    graph.add_node("verification_agent", verification_agent_node)
    graph.add_node("evaluate_progress_and_budget", evaluate_progress_and_budget_node)
    graph.add_node("prepare_human_review", prepare_human_review_node)
    graph.add_node("human_review_interrupt", human_review_interrupt_node)
    graph.add_node("record_human_decisions", record_human_decisions_node)
    graph.add_node("aggregate_risks", aggregate_risks_node)
    graph.add_node("generate_report", generate_report_node)

    graph.add_edge(START, "parse_document")
    graph.add_conditional_edges("parse_document", route_after_parse)
    graph.add_edge("chunk_document", "build_retrieval_indexes")
    graph.add_edge("build_retrieval_indexes", "planning_agent")
    graph.add_edge("planning_agent", "validate_plan")
    graph.add_conditional_edges("validate_plan", route_after_validate_plan)
    graph.add_conditional_edges("dispatch_tasks", route_dispatch, list(ROLE_NODE.values()) + ["aggregate_findings"])
    for node in ROLE_NODE.values():
        graph.add_edge(node, "aggregate_findings")
    graph.add_edge("aggregate_findings", "validate_rule_coverage")
    graph.add_edge("validate_rule_coverage", "validate_citations")
    graph.add_edge("validate_citations", "verification_agent")
    graph.add_edge("verification_agent", "evaluate_progress_and_budget")
    graph.add_conditional_edges("evaluate_progress_and_budget", route_after_eval)
    graph.add_conditional_edges("prepare_human_review", route_human_review)
    graph.add_edge("human_review_interrupt", "record_human_decisions")
    graph.add_edge("record_human_decisions", "aggregate_risks")
    graph.add_edge("aggregate_risks", "generate_report")
    graph.add_edge("generate_report", END)
    return graph.compile(checkpointer=checkpointer)


async def run_analysis(
    *,
    pdf_path: str | None,
    runtime: Runtime,
    adapter: RuntimeAdapter,
    thread_id: str,
    checkpointer: AsyncSqliteSaver | None,
    interactive: bool = True,
    initial: AnalysisState | None = None,
    resume: dict | None = None,
) -> AnalysisState:
    compiled = compile_analysis_graph(checkpointer=checkpointer)
    configurable: dict[str, Any] = {
        "thread_id": thread_id,
        "runtime_adapter": adapter,
        "pdf_path": pdf_path,
        "interactive": interactive,
    }
    if initial is not None and initial.get("analysis_id") and initial.get("document"):
        configurable["session"] = AnalysisSession.from_state(initial)  # type: ignore[arg-type]
    config: RunnableConfig = {
        "configurable": configurable,
        "recursion_limit": runtime.settings.execution_limits.langgraph_recursion_limit,
    }
    runtime.logger.emit("analysis_started", component="graph", metadata={"thread_id": thread_id})
    tracer = runtime.tracer
    previous = dict((initial or {}).get("observability_context") or {})
    run_kind = "continuation" if resume is not None else "analysis"
    with tracer.analysis_root(
        name=CONTINUATION_RUN_NAME if resume is not None else ROOT_RUN_NAME,
        metadata=root_metadata(
            runtime,
            thread_id=thread_id,
            run_kind=run_kind,
            interactive=interactive,
            previous_context=previous,
        ),
    ):
        if resume is not None:
            result = await compiled.ainvoke(Command(resume=resume), config)
        else:
            state = dict(initial or {"execution_budget": initial_execution_budget()})
            state["observability_context"] = tracer.correlation_context(
                analysis_id=runtime.analysis_id, thread_id=thread_id, previous=previous
            )
            result = await compiled.ainvoke(state, config)
        status = final_status(result)
        tracer.finish(
            result, status=status, final=status != "interrupted_for_human_review"
        )
    tracer.flush()
    return result  # type: ignore[return-value]