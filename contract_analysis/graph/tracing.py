"""Graph-level tracing helpers (phase keys, root metadata, final status)."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from contract_analysis.core.models import AnalysisRunStatus
from contract_analysis.observability.instrument import ReviewInstrumentation
from contract_analysis.observability.metrics import METRIC_SCHEMA_VERSION
from contract_analysis.observability.tracer import AnalysisTracer, disable_langchain_autotracing

HUMAN_REVIEW_PHASE = "human_review"

_DISABLED = AnalysisTracer.disabled()
APP_NAME = "contract-analysis"
APP_VERSION = "0.2.0"


def tracer_from_config(config: RunnableConfig) -> AnalysisTracer:
    adapter = (config.get("configurable") or {}).get("runtime_adapter")
    runtime = getattr(adapter, "runtime", None)
    tracer = getattr(runtime, "tracer", None)
    return tracer if isinstance(tracer, AnalysisTracer) else _DISABLED


def instrumentation_from_config(config: RunnableConfig) -> ReviewInstrumentation | None:
    configurable = config.get("configurable") or {}
    instrument = configurable.get("instrumentation")
    if isinstance(instrument, ReviewInstrumentation):
        return instrument
    adapter = configurable.get("runtime_adapter")
    runtime = getattr(adapter, "runtime", None)
    instrument = getattr(runtime, "instrumentation", None)
    return instrument if isinstance(instrument, ReviewInstrumentation) else None


def iteration_tags(iteration: int | None) -> list[str]:
    return [f"iteration:{iteration}"] if iteration is not None else []


def root_metadata(
    runtime: Any,
    *,
    thread_id: str,
    run_kind: str,
    interactive: bool,
    previous_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stable root-run metadata keys (also usable as dataset/experiment filters)."""
    settings = runtime.settings
    tracer: AnalysisTracer = runtime.tracer
    previous = previous_context or {}
    metadata: dict[str, Any] = {
        "app": APP_NAME,
        "app_version": APP_VERSION,
        "metric_schema_version": METRIC_SCHEMA_VERSION,
        "analysis_id": runtime.analysis_id,
        "thread_id": thread_id,
        "run_kind": run_kind,
        "interactive": interactive,
        "trace_content_mode": tracer.settings.content_mode,
        "model": settings.contract_analysis_model,
    }
    if runtime.document_id and runtime.document_id != "pending":
        metadata["document_id"] = runtime.document_id
    if run_kind == "continuation":
        metadata["continuation_of_trace_id"] = previous.get("root_trace_id")
        metadata["continuation_of_run_id"] = previous.get("root_run_id")
        metadata["previous_trace_id"] = previous.get("latest_trace_id")
        metadata["continuation_index"] = len(previous.get("trace_ids") or [])
    return metadata


def final_status(result: Any) -> str:
    if not isinstance(result, dict):
        return "no_result"
    if result.get("__interrupt__"):
        return "interrupted_for_human_review"
    run_status = result.get("run_status")
    if run_status == AnalysisRunStatus.AWAITING_HUMAN:
        return "interrupted_for_human_review"
    if run_status == AnalysisRunStatus.INCOMPLETE:
        return "incomplete"
    if run_status == AnalysisRunStatus.FAILED:
        return "failed"
    report = result.get("final_report")
    if report is None:
        return "no_report"
    return str(report.overall_analysis_status.value).lower()


def review_root_inputs(*, analysis_id: str, filename: str | None = None) -> dict[str, Any]:
    """Metadata-only root inputs. Never include contract text."""
    payload: dict[str, Any] = {"analysis_id": analysis_id}
    if filename:
        payload["filename"] = filename
    return payload


__all__ = [
    "APP_NAME",
    "APP_VERSION",
    "HUMAN_REVIEW_PHASE",
    "disable_langchain_autotracing",
    "final_status",
    "instrumentation_from_config",
    "iteration_tags",
    "review_root_inputs",
    "root_metadata",
    "tracer_from_config",
]
