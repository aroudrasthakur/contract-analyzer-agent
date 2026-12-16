"""Graph-level tracing helpers (phase keys, root metadata, final status)."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from contract_analysis.core.models import SpecialistRole
from contract_analysis.observability.metrics import METRIC_SCHEMA_VERSION
from contract_analysis.observability.tracer import AnalysisTracer

INGESTION_PHASE = "ingestion"
SPECIALIST_PHASE = "specialists"
HUMAN_REVIEW_PHASE = "human_review"
REPLAN_TRIGGER_NOTE = "replan_trigger"

ROLE_SPAN_NAMES: dict[SpecialistRole, str] = {
    SpecialistRole.FINANCIAL: "Financial Agent",
    SpecialistRole.OBLIGATIONS: "Obligations Agent",
    SpecialistRole.LEGAL_RISK: "Legal Risk Agent",
    SpecialistRole.LIFECYCLE: "Lifecycle Agent",
    SpecialistRole.COMPLETENESS: "Completeness Agent",
}

_DISABLED = AnalysisTracer.disabled()
APP_NAME = "contract-analysis"
APP_VERSION = "0.1.0"


def tracer_from_config(config: RunnableConfig) -> AnalysisTracer:
    adapter = (config.get("configurable") or {}).get("runtime_adapter")
    runtime = getattr(adapter, "runtime", None)
    tracer = getattr(runtime, "tracer", None)
    return tracer if isinstance(tracer, AnalysisTracer) else _DISABLED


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
        "embedding_model": settings.contract_analysis_embedding_model,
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
    report = result.get("final_report")
    if report is None:
        return "no_report"
    return str(report.overall_analysis_status.value).lower()
