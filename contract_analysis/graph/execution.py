"""Start, inspect, resume, and report architecture-v2 review threads."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.types import INTERRUPT
from langgraph.errors import GraphRecursionError
from langgraph.types import Command

from contract_analysis.core.config import Settings
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisRunStatus,
    CompanyPolicy,
    ContractReport,
    ExecutionMetrics,
    OverallStatus,
)
from contract_analysis.core.state import ReviewState, new_analysis_id
from contract_analysis.graph.review import compile_review_graph
from contract_analysis.graph.tracing import review_root_inputs
from contract_analysis.human_review.prepare import pending_review_items
from contract_analysis.observability import ObservabilitySettings, create_tracer
from contract_analysis.observability.metrics import compute_review_metrics
from contract_analysis.reporting.report import build_report
from contract_analysis.runtime.adapter import ReviewRuntimeAdapter
from contract_analysis.runtime.checkpoints import (
    REVIEW_CHECKPOINT_NAMESPACE,
    CheckpointFactory,
    _channel_values,
    review_checkpoint_path,
)
from contract_analysis.runtime.context import ReviewRuntime


def _thread_config(
    *,
    thread_id: str,
    adapter: ReviewRuntimeAdapter,
    pdf_path: str | None,
    interactive: bool,
    recursion_limit: int,
    company_policies: list[CompanyPolicy] | None = None,
    company_policy_path: str | None = None,
    document_metadata: dict[str, str] | None = None,
) -> RunnableConfig:
    return {
        "configurable": {
            "thread_id": thread_id,
            "runtime_adapter": adapter,
            "instrumentation": adapter.instrumentation,
            "pdf_path": pdf_path,
            "interactive": interactive,
            "company_policies": company_policies,
            "company_policy_path": company_policy_path,
            "document_metadata": document_metadata or {},
            "model_name": adapter.settings.contract_analysis_model,
        },
        "recursion_limit": recursion_limit,
    }


def _lookup_config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _interrupted(snapshot: Any) -> bool:
    if getattr(snapshot, "interrupts", None):
        return True
    tasks = getattr(snapshot, "tasks", ()) or ()
    for task in tasks:
        if getattr(task, "interrupts", None):
            return True
    return False


async def _mark_recursion_incomplete(
    compiled: Any,
    config: RunnableConfig,
    adapter: ReviewRuntimeAdapter,
) -> ReviewState:
    lookup = {
        "configurable": {
            "thread_id": (config.get("configurable") or {}).get("thread_id"),
        }
    }
    snapshot = await compiled.aget_state(lookup)
    values: dict[str, Any] = dict(snapshot.values or {})
    errors = list(values.get("errors") or [])
    message = "graph recursion limit reached; execution is incomplete"
    if message not in errors:
        errors.append(message)
    values["errors"] = errors
    values["run_status"] = AnalysisRunStatus.INCOMPLETE
    metrics = values.get("execution_metrics")
    if not isinstance(metrics, ExecutionMetrics):
        metrics = adapter.instrumentation.core_metrics()
    metrics = metrics.model_copy(
        update={"recursion_limit": adapter.recursion_limit}
    )
    values["execution_metrics"] = metrics
    report = values.get("final_report")
    if values.get("document") is not None:
        try:
            built = build_report(values)  # type: ignore[arg-type]
            report = built.model_copy(update={"overall_analysis_status": OverallStatus.PARTIAL})
        except Exception:
            from contract_analysis.core.models import (
                Confidence,
                ContractClassification,
                ContractReport,
                ContractType,
            )

            document = values["document"]
            report = ContractReport(
                analysis_id=str(values.get("analysis_id") or ""),
                document_id=document.document_id,
                filename=document.filename,
                classification=values.get("classification")
                or ContractClassification(
                    primary_type=ContractType.UNKNOWN,
                    confidence=Confidence.LOW,
                    explanation="Review stopped at the LangGraph recursion limit.",
                    evidence=[],
                ),
                executive_summary="Execution is incomplete because the LangGraph recursion limit was reached.",
                extraction_warnings=list(document.extraction_warnings),
                execution_metrics=metrics,
                overall_analysis_status=OverallStatus.PARTIAL,
            )
    update = {
        "run_status": AnalysisRunStatus.INCOMPLETE,
        "errors": errors,
        "final_report": report,
        "execution_metrics": metrics,
        "recursion_limit": adapter.recursion_limit,
        "observability_context": adapter.instrumentation.persist_context(
            values.get("observability_context") or {}
        ),
    }
    try:
        await compiled.aupdate_state(lookup, update)
    except Exception:
        values.update(update)
        return values  # type: ignore[return-value]
    refreshed = await compiled.aget_state(lookup)
    merged = dict(values)
    merged.update(refreshed.values or update)
    return merged  # type: ignore[return-value]


async def start_review(
    *,
    pdf_path: str | Path,
    settings: Settings,
    analysis_id: str | None = None,
    company_policies: list[CompanyPolicy] | None = None,
    company_policy_path: str | Path | None = None,
    interactive: bool = True,
    review_model: Any | None = None,
    summary_model: Any | None = None,
    tracer: Any | None = None,
) -> ReviewState:
    """Start a new architecture-v2 analysis. Thread id equals analysis id."""
    path = str(Path(pdf_path))
    aid = analysis_id or new_analysis_id(stable_id("pending", Path(path).name, uuid4().hex))
    tracer = tracer or create_tracer(ObservabilitySettings.from_env())
    runtime = ReviewRuntime.from_settings(
        settings,
        analysis_id=aid,
        document_id="pending",
        thread_id=aid,
        tracer=tracer,
        review_model=review_model,
        summary_model=summary_model,
    )
    adapter = ReviewRuntimeAdapter(runtime)
    factory = CheckpointFactory(settings)
    recursion_limit = settings.execution_limits.langgraph_recursion_limit
    runtime.instrumentation.start_correlation(
        analysis_id=aid,
        thread_id=aid,
        model=settings.contract_analysis_model,
        recursion_limit=recursion_limit,
    )
    initial: ReviewState = {
        "analysis_id": aid,
        "architecture_version": "2",
        "company_policies": company_policies,
        "recursion_limit": recursion_limit,
        "execution_metrics": ExecutionMetrics(recursion_limit=recursion_limit),
        "run_status": AnalysisRunStatus.IN_PROGRESS,
        "errors": [],
        "observability_context": {},
    }
    config = _thread_config(
        thread_id=aid,
        adapter=adapter,
        pdf_path=path,
        interactive=interactive,
        recursion_limit=recursion_limit,
        company_policies=company_policies,
        company_policy_path=str(company_policy_path) if company_policy_path else None,
    )
    async with factory.review_session() as checkpointer:
        compiled = compile_review_graph(checkpointer=checkpointer)
        with runtime.instrumentation.analysis_execution(
            continuation=False,
            inputs=review_root_inputs(analysis_id=aid, filename=Path(path).name),
        ):
            try:
                result = await compiled.ainvoke(initial, config)
            except GraphRecursionError:
                return await _mark_recursion_incomplete(compiled, config, adapter)
        if isinstance(result, dict) and result.get("__interrupt__"):
            snapshot = await compiled.aget_state(_lookup_config(aid))
            values = dict(snapshot.values or {})
            values["run_status"] = AnalysisRunStatus.AWAITING_HUMAN
            return values  # type: ignore[return-value]
        return result  # type: ignore[return-value]


CANCELLED_MESSAGE = "Analysis cancelled by user."
_TERMINAL_RUN_STATUSES = {
    AnalysisRunStatus.COMPLETE,
    AnalysisRunStatus.INCOMPLETE,
    AnalysisRunStatus.FAILED,
}


def run_status_value(value: Any) -> str:
    if hasattr(value, "value"):
        return str(value.value)
    return str(value or "")


def is_terminal_run_status(value: Any) -> bool:
    return run_status_value(value) in {item.value for item in _TERMINAL_RUN_STATUSES}


async def mark_review_cancelled(
    analysis_id: str,
    *,
    settings: Settings,
) -> ReviewState:
    """Persist an incomplete cancelled run without deleting checkpoint evidence."""
    state = await get_review_state(analysis_id, settings=settings)
    values: dict[str, Any] = dict(state or {})
    values["analysis_id"] = analysis_id
    values.setdefault("architecture_version", "2")
    errors = [str(item) for item in (values.get("errors") or [])]
    if CANCELLED_MESSAGE not in errors:
        errors.append(CANCELLED_MESSAGE)
    values["errors"] = errors
    values["run_status"] = AnalysisRunStatus.INCOMPLETE
    if values.get("document") is not None:
        try:
            report = build_report(values)  # type: ignore[arg-type]
            values["final_report"] = report.model_copy(
                update={"overall_analysis_status": OverallStatus.PARTIAL}
            )
        except Exception:
            pass
    return await persist_review_state(values, settings=settings)  # type: ignore[arg-type]


async def persist_review_state(
    state: ReviewState,
    *,
    settings: Settings,
) -> ReviewState:
    """Persist a ReviewState snapshot into the architecture-v2 checkpoint file."""
    analysis_id = str(state.get("analysis_id") or "")
    if not analysis_id:
        raise ValueError("persist_review_state requires analysis_id")
    factory = CheckpointFactory(settings)
    async with factory.review_session() as checkpointer:
        compiled = compile_review_graph(checkpointer=checkpointer)
        lookup = _lookup_config(analysis_id)
        await compiled.aupdate_state(lookup, dict(state))
        snapshot = await compiled.aget_state(lookup)
        values = dict(snapshot.values or {})
        if not values:
            raise RuntimeError(f"failed to persist review checkpoint for {analysis_id}")
        return values  # type: ignore[return-value]


def _tuple_interrupted(tup: Any) -> bool:
    for write in getattr(tup, "pending_writes", None) or ():
        channel = write[1] if isinstance(write, (tuple, list)) and len(write) > 1 else None
        if channel == INTERRUPT:
            return True
    return False


def _transient_checkpoint_error(exc: Exception) -> bool:
    name = exc.__class__.__name__.lower()
    message = str(exc).lower()
    return (
        "operationalerror" in name
        or "locked" in message
        or "busy" in message
        or "readonly" in message
    )


async def get_review_state(
    analysis_id: str,
    *,
    settings: Settings,
) -> ReviewState | None:
    factory = CheckpointFactory(settings)
    if not factory.review_db_path.exists():
        return None
    async with factory.review_read_session() as checkpointer:
        compiled = compile_review_graph(checkpointer=checkpointer)
        snapshot = await compiled.aget_state(_lookup_config(analysis_id))
        if not snapshot.values:
            return None
        return dict(snapshot.values)  # type: ignore[return-value]


async def is_review_interrupted(analysis_id: str, *, settings: Settings) -> bool:
    factory = CheckpointFactory(settings)
    if not factory.review_db_path.exists():
        return False
    async with factory.review_read_session() as checkpointer:
        tup = await checkpointer.aget_tuple(_lookup_config(analysis_id))
        if tup is None:
            return False
        if _tuple_interrupted(tup):
            return True
        compiled = compile_review_graph(checkpointer=checkpointer)
        snapshot = await compiled.aget_state(_lookup_config(analysis_id))
        return _interrupted(snapshot)


async def read_review_snapshot(
    analysis_id: str,
    *,
    settings: Settings,
) -> tuple[dict[str, Any] | None, bool, str | None]:
    """Read merged review state and interrupt flag in one checkpoint session."""
    from contract_analysis.core.models import ARCHITECTURE_VERSION

    factory = CheckpointFactory(settings)
    if not factory.review_db_path.exists():
        return None, False, None
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            async with factory.review_read_session() as checkpointer:
                lookup = _lookup_config(analysis_id)
                tup = await checkpointer.aget_tuple(lookup)
                if tup is None:
                    return None, False, None
                values = _channel_values(tup.checkpoint) or {}
                version = str(values.get("architecture_version") or "")
                if version and version != ARCHITECTURE_VERSION:
                    return None, False, f"checkpoint architecture_version {version!r} is not supported"
                interrupted = _tuple_interrupted(tup)
                compiled = compile_review_graph(checkpointer=checkpointer)
                snapshot = await compiled.aget_state(lookup)
                merged = dict(snapshot.values or values)
                if not interrupted:
                    interrupted = _interrupted(snapshot)
                return merged, interrupted, None
        except FileNotFoundError:
            return None, False, None
        except Exception as exc:  # noqa: BLE001 - API maps unreadable checkpoints to 409
            last_error = exc
            message = str(exc).lower()
            if "not a database" in message or "malformed" in message or "corrupt" in message:
                return None, False, f"corrupted checkpoint database: {exc.__class__.__name__}"
            if _transient_checkpoint_error(exc) and attempt < 4:
                await asyncio.sleep(0.05 * (attempt + 1))
                continue
            return None, False, f"incompatible checkpoint payload: {exc.__class__.__name__}"
    assert last_error is not None
    return None, False, f"incompatible checkpoint payload: {last_error.__class__.__name__}"


async def get_pending_human_review_items(
    analysis_id: str,
    *,
    settings: Settings,
) -> list[Any]:
    state = await get_review_state(analysis_id, settings=settings)
    if state is None:
        return []
    return pending_review_items(state)


async def resume_review(
    analysis_id: str,
    decisions: list[dict[str, Any]] | dict[str, Any],
    *,
    settings: Settings,
    interactive: bool = True,
    review_model: Any | None = None,
    summary_model: Any | None = None,
    tracer: Any | None = None,
) -> ReviewState:
    """Resume an interrupted review with ``Command(resume=...)``."""
    tracer = tracer or create_tracer(ObservabilitySettings.from_env())
    factory = CheckpointFactory(settings)
    recursion_limit = settings.execution_limits.langgraph_recursion_limit
    async with factory.review_session() as checkpointer:
        compiled = compile_review_graph(checkpointer=checkpointer)
        lookup = _lookup_config(analysis_id)
        snapshot = await compiled.aget_state(lookup)
        values = dict(snapshot.values or {})
        if not values:
            raise FileNotFoundError(f"No review checkpoint for analysis id {analysis_id}")
        document = values.get("document")
        previous = dict(values.get("observability_context") or {})
        runtime = ReviewRuntime.from_settings(
            settings,
            analysis_id=str(values.get("analysis_id") or analysis_id),
            document_id=document.document_id if document is not None else "pending",
            thread_id=analysis_id,
            tracer=tracer,
            review_model=review_model,
            summary_model=summary_model,
        )
        runtime.instrumentation.restore_metrics(previous)
        runtime.instrumentation.start_correlation(
            analysis_id=runtime.analysis_id,
            thread_id=analysis_id,
            document_hash=runtime.document_id if runtime.document_id != "pending" else None,
            model=settings.contract_analysis_model,
            recursion_limit=recursion_limit,
            previous=previous,
        )
        runtime.instrumentation.record_human_wait_from_context(previous)
        adapter = ReviewRuntimeAdapter(runtime)
        config = _thread_config(
            thread_id=analysis_id,
            adapter=adapter,
            pdf_path=None,
            interactive=interactive,
            recursion_limit=int(values.get("recursion_limit") or recursion_limit),
        )
        payload = decisions if isinstance(decisions, dict) else {"decisions": decisions}
        with runtime.instrumentation.analysis_execution(
            continuation=True,
            previous_context=previous,
            inputs=review_root_inputs(analysis_id=analysis_id),
        ):
            try:
                result = await compiled.ainvoke(Command(resume=payload), config)
            except GraphRecursionError:
                return await _mark_recursion_incomplete(compiled, config, adapter)
        if isinstance(result, dict) and result.get("__interrupt__"):
            refreshed = await compiled.aget_state(lookup)
            paused = dict(refreshed.values or {})
            paused["run_status"] = AnalysisRunStatus.AWAITING_HUMAN
            return paused  # type: ignore[return-value]
        return result  # type: ignore[return-value]


async def get_report_state(
    analysis_id: str,
    *,
    settings: Settings,
) -> ContractReport | None:
    state = await get_review_state(analysis_id, settings=settings)
    if state is None:
        return None
    report = state.get("final_report")
    return report if isinstance(report, ContractReport) else None


async def get_review_metrics(
    analysis_id: str,
    *,
    settings: Settings,
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if state is None:
        state = await get_review_state(analysis_id, settings=settings)
    if state is None:
        return {}
    metrics = state.get("execution_metrics")
    payload = compute_review_metrics(state)
    if isinstance(metrics, ExecutionMetrics):
        payload["execution_metrics"] = metrics.model_dump(mode="json")
    elif isinstance(metrics, dict):
        payload["execution_metrics"] = dict(metrics)
    else:
        payload["execution_metrics"] = {}
    payload["recursion_limit"] = state.get("recursion_limit")
    payload["run_status"] = (
        state.get("run_status").value
        if hasattr(state.get("run_status"), "value")
        else state.get("run_status")
    )
    payload["checkpoint_path"] = str(review_checkpoint_path(settings.contract_analysis_db_path))
    payload["checkpoint_namespace"] = REVIEW_CHECKPOINT_NAMESPACE
    return payload


# CLI-facing aliases for Phase 5.
start_analysis = start_review
resume_analysis = resume_review
get_analysis_status = get_review_state
get_analysis_metrics = get_review_metrics
get_analysis_report = get_report_state
