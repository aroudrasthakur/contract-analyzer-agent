"""Optional LangSmith observability (metadata-only by default; never fails analysis)."""

from contract_analysis.observability.client import (
    build_langsmith_client,
    create_tracer,
    tracing_notices,
)
from contract_analysis.observability.config import ObservabilitySettings, TracingStatus
from contract_analysis.observability.correlation import (
    CorrelationRecord,
    correlation_from_context,
    git_commit_id,
    merge_correlation,
)
from contract_analysis.observability.errors import categorize_error, is_graph_interrupt
from contract_analysis.observability.instrument import (
    NODE_SPAN_NAMES,
    ReviewInstrumentation,
    SPAN_CITATION_VALIDATION,
    SPAN_DOCUMENT_INGESTION,
    SPAN_MODEL_CALL,
    SPAN_REVIEW_AGENT,
    SPAN_RULE_COVERAGE,
    SPAN_TOOL_EXECUTION,
)
from contract_analysis.observability.metrics import (
    METRIC_KEYS,
    METRIC_SCHEMA_VERSION,
    REVIEW_METRIC_SCHEMA_VERSION,
    compute_deterministic_metrics,
    compute_review_metrics,
)
from contract_analysis.observability.privacy import (
    fingerprint,
    make_anonymizer,
    redact_secrets,
    sanitize_payload,
)
from contract_analysis.observability.snapshot import (
    ExecutionMetricsSnapshot,
    MetricsCollector,
    persist_snapshot,
    snapshot_from_context,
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
    "CorrelationRecord",
    "ExecutionMetricsSnapshot",
    "METRIC_KEYS",
    "METRIC_SCHEMA_VERSION",
    "MetricsCollector",
    "NODE_SPAN_NAMES",
    "ObservabilitySettings",
    "REVIEW_METRIC_SCHEMA_VERSION",
    "ROOT_RUN_NAME",
    "ReviewInstrumentation",
    "SPAN_CITATION_VALIDATION",
    "SPAN_DOCUMENT_INGESTION",
    "SPAN_MODEL_CALL",
    "SPAN_REVIEW_AGENT",
    "SPAN_RULE_COVERAGE",
    "SPAN_TOOL_EXECUTION",
    "Span",
    "TracingStatus",
    "activate",
    "build_langsmith_client",
    "categorize_error",
    "child_span",
    "compute_deterministic_metrics",
    "compute_review_metrics",
    "correlation_from_context",
    "create_tracer",
    "current_correlation",
    "current_span",
    "disable_langchain_autotracing",
    "fingerprint",
    "git_commit_id",
    "is_graph_interrupt",
    "make_anonymizer",
    "merge_correlation",
    "persist_snapshot",
    "record_event",
    "record_tool_rejection",
    "redact_secrets",
    "sanitize_payload",
    "snapshot_from_context",
    "tracing_notices",
]
