"""Sanitizing LangSmith client construction and tracer factory."""

from __future__ import annotations

from typing import Any, Callable

from contract_analysis.observability.config import ObservabilitySettings, TracingStatus
from contract_analysis.observability.privacy import make_anonymizer
from contract_analysis.observability.tracer import AnalysisTracer

ClientFactory = Callable[..., Any]


def build_langsmith_client(
    settings: ObservabilitySettings,
    *,
    error_callback: Callable[[Exception], None] | None = None,
) -> Any:
    """
    LangSmith client whose ``anonymizer`` sanitizes inputs, outputs, metadata,
    and error strings before upload (applied after the tracer's own sanitization).
    """
    from langsmith import Client

    if settings.api_key is None:
        raise ValueError("LangSmith API key is required to build a client")
    return Client(
        api_url=settings.endpoint,
        api_key=settings.api_key.get_secret_value(),
        anonymizer=make_anonymizer(content_mode=settings.trace_content),
        tracing_error_callback=error_callback,
        timeout_ms=(5_000, 15_000),
    )


def create_tracer(
    settings: ObservabilitySettings,
    *,
    client: Any | None = None,
    client_factory: ClientFactory | None = None,
) -> AnalysisTracer:
    """Build a tracer; falls back to local-only tracing on any configuration problem."""
    status = settings.status()
    tracer = AnalysisTracer(settings, client=None, status=status)
    if status != TracingStatus.ENABLED:
        return tracer
    if client is not None:
        tracer.attach_client(client)
        return tracer
    factory = client_factory or build_langsmith_client
    try:
        built = factory(settings, error_callback=tracer.on_export_error)
    except ImportError:
        tracer.status = TracingStatus.SDK_UNAVAILABLE
        return tracer
    except Exception:  # noqa: BLE001 - misconfiguration must not stop analysis
        tracer.status = TracingStatus.CLIENT_INIT_FAILED
        return tracer
    tracer.attach_client(built)
    return tracer


def tracing_notices(tracer: AnalysisTracer) -> list[str]:
    """Human-readable stderr notices describing tracing state (no secrets)."""
    settings = tracer.settings
    status = tracer.status
    if status == TracingStatus.DISABLED_BY_CONFIG:
        return []
    if not tracer.enabled:
        reasons = {
            TracingStatus.MISSING_API_KEY: "LANGSMITH_API_KEY is not set",
            TracingStatus.INVALID_API_KEY: "LANGSMITH_API_KEY is malformed",
            TracingStatus.INVALID_ENDPOINT: "LANGSMITH_ENDPOINT is not a valid http(s) URL",
            TracingStatus.CLIENT_INIT_FAILED: "the LangSmith client could not be initialized",
            TracingStatus.SDK_UNAVAILABLE: "the langsmith package is not installed",
        }
        reason = reasons.get(status, status)
        return [
            f"LangSmith tracing requested but disabled: {reason}. "
            "Analysis continues with local JSONL logging only."
        ]
    notices = [
        f"LangSmith tracing enabled (project={settings.project}, "
        f"endpoint={settings.endpoint}, mode={settings.content_mode})."
    ]
    if settings.trace_content:
        notices.append(
            "WARNING: CONTRACT_ANALYSIS_TRACE_CONTENT=true - contract text, clause excerpts, "
            "quotes, prompts, model responses, and reviewer decision text will be sent to "
            "LangSmith. Credentials are still redacted."
        )
    else:
        notices.append(
            "LangSmith metadata-only mode: contract text, prompts, quotes, amounts, party "
            "names, and reviewer input are not sent."
        )
    return notices
