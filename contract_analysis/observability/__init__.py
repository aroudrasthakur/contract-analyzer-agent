"""Optional LangSmith observability (metadata-only by default; never fails analysis)."""

from contract_analysis.observability.client import (
    build_langsmith_client,
    create_tracer,
    tracing_notices,
)
from contract_analysis.observability.config import ObservabilitySettings, TracingStatus
from contract_analysis.observability.errors import categorize_error, is_graph_interrupt
from contract_analysis.observability.metrics import (
    METRIC_KEYS,
    METRIC_SCHEMA_VERSION,
    compute_deterministic_metrics,
)
from contract_analysis.observability.privacy import (
    fingerprint,
    make_anonymizer,
    redact_secrets,
    sanitize_payload,
)
from contract_analysis.observability.tracer import (
    CONTINUATION_RUN_NAME,
    ROOT_RUN_NAME,
    AnalysisTracer,
    Span,
    activate,
    child_span,
    current_correlation,
    current_span,
    disable_langchain_autotracing,
    record_event,
    record_tool_rejection,
)

__all__ = [
    "AnalysisTracer",
    "CONTINUATION_RUN_NAME",
    "METRIC_KEYS",
    "METRIC_SCHEMA_VERSION",
    "ObservabilitySettings",
    "ROOT_RUN_NAME",
    "Span",
    "TracingStatus",
    "activate",
    "build_langsmith_client",
    "categorize_error",
    "child_span",
    "compute_deterministic_metrics",
    "create_tracer",
    "current_correlation",
    "current_span",
    "disable_langchain_autotracing",
    "fingerprint",
    "is_graph_interrupt",
    "make_anonymizer",
    "record_event",
    "record_tool_rejection",
    "redact_secrets",
    "sanitize_payload",
    "tracing_notices",
]
