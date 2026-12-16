"""Compile and run the contract analysis LangGraph workflow."""

from __future__ import annotations

import sys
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
from contract_analysis.human_review import prepare_review_items, validate_human_decision
from contract_analysis.human_review.serialize import human_review_items_from_payloads, review_item_to_payload
from contract_analysis.ingestion import chunk_document, parse_pdf
from contract_analysis.planning import create_plan, replan, validate_plan
from contract_analysis.reporting import aggregate_risks, build_report
from contract_analysis.retrieval import build_indexes
from contract_analysis.rules.loader import load_general_rules
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.budget import VERIFICATION_TASK_ID
from contract_analysis.runtime.context import Runtime
from contract_analysis.runtime.errors import BudgetExhaustedError
from contract_analysis.validation import validate_citations, validate_rule_coverage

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


def _sync_session(config: RunnableConfig, state: AnalysisState) -> AnalysisSession:
    session = AnalysisSession.from_state(state)
    adapter = _adapter(config)
    adapter.session = session
    _cfg(config)["session"] = session
    return session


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
    pdf_path = _cfg(config).get("pdf_path")
    if not pdf_path:
        return {
            "ingestion_failed": True,
            "errors": ["missing pdf_path in run configuration"],
        }
    adapter.runtime.logger.emit("node_started", component="parse_document")
    try:
        document = parse_pdf(pdf_path)
    except Exception as exc:
        adapter.runtime.logger.emit(
            "node_failed",
            component="parse_document",
            error_category=exc.__class__.__name__,
        )
        from contract_analysis.core.ids import sha256_bytes

        path_blob = str(pdf_path).encode("utf-8")
        return {
            "ingestion_failed": True,
            "analysis_id": state.get("analysis_id")
            or stable_id("analysis", sha256_bytes(path_blob)),
            "errors": [f"pdf parse failed: {exc.__class__.__name__}"],
        }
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
    adapter.runtime.logger.emit("node_started", component="chunk_document")
    chunks = chunk_document(state["document"])
    _sync_session(config, {**state, "clause_chunks": chunks})
    adapter.runtime.logger.emit(
        "node_completed",
        component="chunk_document",
        metadata={"chunk_count": len(chunks)},
    )
    return {"clause_chunks": chunks}


async def build_retrieval_indexes_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    adapter.runtime.logger.emit("node_started", component="build_retrieval_indexes")
    tags = state.get("chunk_tags") or {}
    service = await build_indexes(
        state["clause_chunks"],
        adapter.runtime,
        document=state["document"],
        chunk_tags=tags,
    )
    adapter.set_retrieval(service)
    _cfg(config)["retrieval_service"] = service
    budget = adapter.runtime.snapshot_budget()
    adapter.runtime.logger.emit("node_completed", component="build_retrieval_indexes")
    return {"execution_budget": budget}


async def planning_agent_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    session = _sync_session(config, state)
    adapter.runtime.logger.emit("node_started", component="planning_agent")
    iteration = int(state.get("iteration", 0))
    validation_issues = list((state.get("validation_issues") or {}).values())
    use_replan = iteration > 0 or bool(validation_issues)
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
        return {
            "errors": [f"planning failed: {exc.__class__.__name__}"],
            "investigation_complete": True,
        }
    updates = {
        "plan": plan,
        "classification": plan.classification,
        "rule_assignments": {a.rule_id: a for a in plan.rule_assignments},
        "chunk_tags": {t.chunk_id: t for t in plan.chunk_tags},
        "iteration": plan.iteration,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }
    adapter.runtime.logger.emit(
        "plan_generated",
        component="planning_agent",
        metadata={"task_count": len(plan.tasks), "iteration": plan.iteration},
    )
    session.apply_state_updates({**state, **updates})  # type: ignore[arg-type]
    return updates


async def validate_plan_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    adapter.runtime.logger.emit("node_started", component="validate_plan")
    plan = state.get("plan")
    if plan is None:
        return {"errors": ["missing plan"], "investigation_complete": True}
    issues = validate_plan(plan, state)
    updates: dict = {
        "validation_issues": issues,
        "plan_correction_attempts": int(state.get("plan_correction_attempts", 0)),
    }
    if issues:
        adapter.runtime.logger.emit(
            "plan_validation_failed",
            component="validate_plan",
            metadata={"issue_count": len(issues)},
        )
        attempts = int(state.get("plan_correction_attempts", 0))
        if attempts < adapter.limits.max_replanning_rounds and adapter.planning_budget_available():
            updates["plan_correction_attempts"] = attempts + 1
            updates["pending_tasks"] = []
        else:
            valid_tasks = _filter_valid_tasks(plan.tasks, state, issues)
            updates["pending_tasks"] = valid_tasks
            updates["dispatch_batch_task_ids"] = [t.task_id for t in valid_tasks]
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
    issues = list((state.get("validation_issues") or {}).values())
    attempts = int(state.get("plan_correction_attempts", 0))
    if issues and attempts > 0 and attempts <= 2 and not state.get("pending_tasks"):
        return "planning_agent"
    return "dispatch_tasks"


def dispatch_tasks_node(state: AnalysisState, config: RunnableConfig) -> dict:
    _sync_session(config, state)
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
    task: AnalysisTask = state["task"]
    adapter = _adapter(config)
    session: AnalysisSession = _adapter(config).session or _cfg(config)["session"]
    worker_slice = _worker_state(session, task)
    adapter.runtime.logger.emit(
        "task_started",
        component=ROLE_NODE[task.agent_role],
        task_id=task.task_id,
        metadata={"agent_role": task.agent_role.value},
    )
    outcome = TaskOutcome.SUCCESS
    findings: list = []
    errors: list[str] = []
    try:
        findings = await analyze_task(task, worker_slice, adapter)
        reviewed = list(task.initial_chunk_ids)
        for finding in findings:
            reviewed.extend(finding.related_chunk_ids)
            reviewed.extend(finding.reviewed_chunk_ids)
        task = task.model_copy(
            update={"reviewed_chunk_ids": sorted(set(reviewed))}
        )
    except BudgetExhaustedError:
        outcome = TaskOutcome.BUDGET_EXHAUSTED
        errors.append(f"task {task.task_id} budget exhausted")
    except Exception as exc:
        outcome = TaskOutcome.FAILED
        errors.append(f"task {task.task_id} failed: {exc.__class__.__name__}")
    adapter.runtime.logger.emit(
        "task_completed" if outcome == TaskOutcome.SUCCESS else "task_failed",
        component=ROLE_NODE[task.agent_role],
        task_id=task.task_id,
        metadata={"outcome": outcome.value},
    )
    return {
        "findings": findings,
        "completed_task_ids": [task.task_id],
        "task_outcomes": {task.task_id: outcome.value},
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
    adapter.runtime.logger.emit("node_started", component="aggregate_findings")
    batch = list(state.get("dispatch_batch_task_ids") or [])
    outcomes = dict(state.get("task_outcomes") or {})
    for task_id in batch:
        if task_id not in outcomes:
            outcomes[task_id] = TaskOutcome.CANCELLED.value
    _sync_session(config, state)
    adapter.runtime.logger.emit("node_completed", component="aggregate_findings")
    return {"task_outcomes": outcomes, "execution_budget": adapter.runtime.snapshot_budget()}


async def validate_rule_coverage_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    adapter.runtime.logger.emit("node_started", component="validate_rule_coverage")
    issues = validate_rule_coverage(state)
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
    adapter.runtime.logger.emit("node_started", component="validate_citations")
    issues = validate_citations(state)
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
    adapter.runtime.logger.emit("node_started", component="verification_agent")
    try:
        adapter.runtime.budget.consume_verification_round()
    except BudgetExhaustedError:
        adapter.runtime.logger.emit("budget_exhausted", component="verification_agent")
        return {
            "investigation_complete": True,
            "execution_budget": adapter.runtime.snapshot_budget(),
        }
    try:
        if adapter.can_invoke_llm():
            results = await verify_findings(state, adapter)
        else:
            results = []
    except Exception as exc:
        return {
            "errors": [f"verification failed: {exc.__class__.__name__}"],
            "investigation_complete": True,
            "execution_budget": adapter.runtime.snapshot_budget(),
        }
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
    adapter.runtime.logger.emit("node_started", component="evaluate_progress_and_budget")
    budget = adapter.runtime.budget
    if budget.is_terminated() or not adapter.can_invoke_llm():
        return {
            "investigation_complete": True,
            "execution_budget": adapter.runtime.snapshot_budget(),
        }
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
        return {
            "investigation_complete": True,
            "execution_budget": adapter.runtime.snapshot_budget(),
        }
    if verification_issues and replan_available and adapter.planning_budget_available():
        signatures = [f"issue:{i.issue_id}" for i in verification_issues]
        progressed = adapter.runtime.record_progress_signatures(signatures)
        if not progressed:
            return {
                "investigation_complete": True,
                "execution_budget": adapter.runtime.snapshot_budget(),
            }
        return {
            "investigation_complete": False,
            "iteration": int(state.get("iteration", 0)) + 1,
            "execution_budget": adapter.runtime.snapshot_budget(),
        }
    return {
        "investigation_complete": True,
        "execution_budget": adapter.runtime.snapshot_budget(),
    }


def route_after_eval(state: AnalysisState) -> Literal["planning_agent", "prepare_human_review"]:
    if state.get("investigation_complete"):
        return "prepare_human_review"
    return "planning_agent"


async def prepare_human_review_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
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
    return {
        "human_review_items": merged,
        "awaiting_human_review": bool(merged),
        "execution_budget": budget,
    }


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
    resume_value = interrupt({"review_packages": payloads})
    return _apply_resume_decisions(resume_value, state, items, adapter)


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
    aggregate_risks(state)
    adapter.runtime.logger.emit("node_completed", component="aggregate_risks")
    return {"execution_budget": adapter.runtime.snapshot_budget()}


async def generate_report_node(state: AnalysisState, config: RunnableConfig) -> dict:
    adapter = _adapter(config)
    adapter.runtime.logger.emit("node_started", component="generate_report")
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
    adapter.runtime.logger.emit(
        "report_generated",
        component="generate_report",
        status=report.overall_analysis_status.value,
    )
    adapter.runtime.logger.emit("analysis_completed", component="graph")
    return {"final_report": report, "execution_budget": adapter.runtime.snapshot_budget()}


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
    config: RunnableConfig = {
        "configurable": {
            "thread_id": thread_id,
            "runtime_adapter": adapter,
            "pdf_path": pdf_path,
            "interactive": interactive,
            "session": AnalysisSession.from_state(initial or {}),  # type: ignore[arg-type]
        },
        "recursion_limit": runtime.settings.execution_limits.langgraph_recursion_limit,
    }
    runtime.logger.emit("analysis_started", component="graph", metadata={"thread_id": thread_id})
    if resume is not None:
        result = await compiled.ainvoke(Command(resume=resume), config)
    else:
        state = initial or {"execution_budget": initial_execution_budget()}
        result = await compiled.ainvoke(state, config)
    return result  # type: ignore[return-value]