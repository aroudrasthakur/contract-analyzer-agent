"""Per-analysis LangSmith tracer built on ``RunTree`` with a local no-op fallback.

Instrumentation strategy (single source of spans):

* Every span is created explicitly by this tracer (graph nodes, gateways,
  tools, calculator). LangChain/LangGraph automatic tracing is disabled
  with ``langsmith.tracing_context(enabled=False)`` around graph execution and
  model calls, so no run is ever duplicated and nothing can bypass the
  sanitizing client.
* The active span is held in a ``ContextVar``. asyncio tasks copy the context
  at creation, so nested graph work shares the analysis root.
* When tracing is disabled or unavailable, spans still receive local ids (used
  for JSONL correlation) but nothing is exported.
* Every exporter interaction is guarded: tracing failures are counted and
  reported once, never raised into the analysis.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import uuid
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any, Callable, Iterator

from contract_analysis.observability.config import ObservabilitySettings, TracingStatus
from contract_analysis.observability.errors import categorize_error, is_graph_interrupt
from contract_analysis.observability.privacy import sanitize_payload
from contract_analysis.observability.stats import TraceStats

_log = logging.getLogger(__name__)

ROOT_RUN_NAME = "Contract Analysis"
CONTINUATION_RUN_NAME = "Contract Analysis Continuation"

# (jsonl_event_type, event_name, metadata, severity)
EventSink = Callable[[str, str, dict[str, Any], str], None]

_CURRENT_SPAN: ContextVar[Span | None] = ContextVar(
    "contract_analysis_current_span", default=None
)


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _reset(token: Token) -> None:
    try:
        _CURRENT_SPAN.reset(token)
    except ValueError:
        # Token created in a different context (e.g. generator finalized elsewhere).
        _CURRENT_SPAN.set(None)


class Span:
    """One traced operation. Safe to use whether or not it is exported."""

    def __init__(
        self,
        tracer: AnalysisTracer,
        run: Any | None,
        *,
        name: str,
        run_type: str,
        span_id: str,
        trace_id: str,
        parent_id: str | None,
        metadata: dict[str, Any],
        start_time: datetime,
    ) -> None:
        self._tracer = tracer
        self._run = run
        self.name = name
        self.run_type = run_type
        self.span_id = span_id
        self.trace_id = trace_id
        self.parent_id = parent_id
        self.metadata = metadata
        self.start_time = start_time
        self.end_time: datetime | None = None
        self.status: str | None = None
        self.ended = False
        self._pending_outputs: dict[str, Any] = {}
        self._usage: dict[str, Any] | None = None

    @property
    def tracer(self) -> AnalysisTracer:
        return self._tracer

    @property
    def exported(self) -> bool:
        return self._run is not None

    @property
    def duration_ms(self) -> float:
        end = self.end_time or utcnow()
        return round((end - self.start_time).total_seconds() * 1000.0, 3)

    def correlation(self) -> dict[str, str]:
        return {"trace_id": self.trace_id, "run_id": self.span_id}

    def child(
        self,
        name: str,
        *,
        run_type: str = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Span:
        return self._tracer.start_span(
            name, parent=self, run_type=run_type, inputs=inputs, metadata=metadata, tags=tags
        )

    def add_metadata(self, metadata: dict[str, Any]) -> None:
        self.metadata.update(metadata)
        run = self._run
        if run is not None:
            self._tracer._guard(lambda: run.add_metadata(self._tracer.sanitize(metadata)))

    def set_outputs(self, outputs: dict[str, Any]) -> None:
        self._pending_outputs.update(outputs)

    def set_usage(self, usage: dict[str, Any] | None) -> None:
        """Attach provider token usage. Only LLM leaf spans carry usage."""
        self._usage = usage

    def end(
        self,
        *,
        outputs: dict[str, Any] | None = None,
        error: str | None = None,
        status: str | None = None,
    ) -> None:
        with self._tracer._lock:
            if self.ended:
                return
            self.ended = True
        self.end_time = utcnow()
        if outputs:
            self._pending_outputs.update(outputs)
        resolved = status or ("error" if error else "success")
        self.status = resolved
        run = self._run
        if run is None:
            return

        def _finish() -> None:
            closing = {"status": resolved, "duration_ms": self.duration_ms}
            if error:
                closing["error_category"] = error
            run.add_metadata(self._tracer.sanitize(closing))
            if self._usage:
                run.set(usage_metadata=self._usage)
            run_status = None
            if resolved.startswith("interrupted"):
                run_status = "interrupted"
            elif resolved == "cancelled":
                run_status = "cancelled"
            run.end(
                outputs=self._tracer.sanitize(self._pending_outputs),
                error=error,
                end_time=self.end_time,
                status=run_status,
            )
            run.patch()

        self._tracer._guard(_finish)

    def event(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
        *,
        jsonl_event_type: str = "trace_event",
        severity: str = "INFO",
    ) -> Span:
        """Record a zero-duration child span (decision, guardrail, rejection)."""
        data = dict(metadata or {})
        event_span = self._tracer.start_span(
            name,
            parent=self,
            run_type="chain",
            inputs={},
            metadata={"trace_event": True, "severity": severity, **data},
            tags=["event"],
        )
        event_span.end(outputs=data)
        self._tracer._emit_sink(jsonl_event_type, name, data, severity)
        return event_span


class AnalysisTracer:
    """Tracer for one analysis execution (one root trace per process run)."""

    def __init__(
        self,
        settings: ObservabilitySettings | None = None,
        *,
        client: Any | None = None,
        status: str | None = None,
    ) -> None:
        self.settings = settings or ObservabilitySettings.disabled()
        self._client = client
        self.status = status or (
            TracingStatus.ENABLED if client is not None else TracingStatus.DISABLED_BY_CONFIG
        )
        self.content_mode = bool(self.settings.trace_content)
        self.stats = TraceStats()
        self._lock = threading.RLock()
        self._phases: dict[str, Span] = {}
        self._root: Span | None = None
        self._finished = False
        self._event_sink: EventSink | None = None
        self._notes: dict[str, Any] = {}
        self.last_metrics: dict[str, Any] | None = None

    @classmethod
    def disabled(cls) -> AnalysisTracer:
        return cls()

    @property
    def enabled(self) -> bool:
        return self._client is not None and self.status == TracingStatus.ENABLED

    @property
    def client(self) -> Any | None:
        return self._client

    def attach_client(self, client: Any) -> None:
        self._client = client
        self.status = TracingStatus.ENABLED

    # ------------------------------------------------------------------ safety
    def sanitize(self, payload: Any) -> Any:
        return sanitize_payload(payload, content_mode=self.content_mode)

    def set_event_sink(self, sink: EventSink | None) -> None:
        self._event_sink = sink

    def _emit_sink(
        self, event_type: str, name: str, metadata: dict[str, Any], severity: str
    ) -> None:
        sink = self._event_sink
        if sink is None:
            return
        try:
            sink(event_type, name, metadata, severity)
        except Exception:  # noqa: BLE001 - local logging must not break analysis
            self.stats.record_internal_error()

    def on_export_error(self, exc: BaseException) -> None:
        """Called for synchronous exporter failures and by the client error callback."""
        count = self.stats.record_export_error()
        if count == 1:
            _log.debug("LangSmith export failed (%s)", categorize_error(exc))
            self._emit_sink(
                "observability_degraded",
                "LangSmith export failure",
                {"error_category": categorize_error(exc)},
                "WARNING",
            )

    def _guard(self, fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - observability must never fail analysis
            self.on_export_error(exc)
            return None

    # ------------------------------------------------------------------- spans
    def start_span(
        self,
        name: str,
        *,
        parent: Span | None = None,
        run_type: str = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Span:
        meta = dict(metadata or {})
        local_meta = {**(parent.metadata if parent is not None else {}), **meta}
        start = utcnow()
        run = None
        if self.enabled and (parent is None or parent._run is not None):
            run = self._guard(
                lambda: self._create_run(name, parent, run_type, inputs or {}, meta, tags, start)
            )
        if run is not None:
            span_id, trace_id = str(run.id), str(run.trace_id)
        else:
            span_id = str(uuid.uuid4())
            trace_id = parent.trace_id if parent is not None else span_id
        return Span(
            self,
            run,
            name=name,
            run_type=run_type,
            span_id=span_id,
            trace_id=trace_id,
            parent_id=parent.span_id if parent is not None else None,
            metadata=local_meta,
            start_time=start,
        )

    def _create_run(
        self,
        name: str,
        parent: Span | None,
        run_type: str,
        inputs: dict[str, Any],
        metadata: dict[str, Any],
        tags: list[str] | None,
        start: datetime,
    ) -> Any:
        from langsmith.run_trees import RunTree

        extra = {"metadata": self.sanitize(metadata)}
        clean_inputs = self.sanitize(inputs)
        tag_list = list(tags or [])
        if parent is None:
            run = RunTree(
                name=name,
                run_type=run_type,
                inputs=clean_inputs,
                extra=extra,
                tags=tag_list,
                project_name=self.settings.project,
                ls_client=self._client,
                start_time=start,
            )
        else:
            run = parent._run.create_child(
                name,
                run_type=run_type,
                inputs=clean_inputs,
                extra=extra,
                tags=tag_list,
                start_time=start,
            )
        run.post()
        return run

    @contextlib.contextmanager
    def span(
        self,
        name: str,
        *,
        parent: Span | None = None,
        run_type: str = "chain",
        inputs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Iterator[Span]:
        """Start a span, make it current for nested work, and end it on exit."""
        if parent is None:
            current = _CURRENT_SPAN.get()
            parent = current if current is not None and current.tracer is self else self.root_span()
        span = self.start_span(
            name, parent=parent, run_type=run_type, inputs=inputs, metadata=metadata, tags=tags
        )
        token = _CURRENT_SPAN.set(span)
        try:
            yield span
        except BaseException as exc:
            if is_graph_interrupt(exc):
                span.end(status="interrupted")
            else:
                category = categorize_error(exc)
                span.end(error=category, status="cancelled" if category == "cancelled" else None)
            raise
        else:
            span.end()
        finally:
            _reset(token)

    # -------------------------------------------------------------------- root
    @property
    def root(self) -> Span | None:
        return self._root

    def start_root(
        self,
        name: str = ROOT_RUN_NAME,
        *,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Span:
        with self._lock:
            if self._root is not None and not self._root.ended:
                return self._root
        root = self.start_span(
            name, parent=None, run_type="chain", inputs=inputs, metadata=metadata, tags=tags
        )
        with self._lock:
            self._root = root
            self._finished = False
            self._phases = {}
        return root

    def root_span(self) -> Span:
        root = self._root
        if root is not None and not root.ended:
            return root
        return self.start_root(metadata={"root_created_lazily": True})

    @contextlib.contextmanager
    def analysis_root(
        self,
        *,
        name: str = ROOT_RUN_NAME,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        tags: list[str] | None = None,
    ) -> Iterator[Span]:
        """Root trace for one analysis execution; disables LangChain auto-tracing inside."""
        root = self.start_root(name, metadata=metadata, inputs=inputs, tags=tags)
        token = _CURRENT_SPAN.set(root)
        try:
            with disable_langchain_autotracing():
                yield root
        except BaseException as exc:
            if not self._finished:
                if is_graph_interrupt(exc):
                    self.finish(status="interrupted_for_human_review", final=False)
                else:
                    self.finish(status="error", error=categorize_error(exc))
            raise
        else:
            if not self._finished:
                self.finish(status="incomplete")
        finally:
            _reset(token)

    # ------------------------------------------------------------------ phases
    def start_phase(
        self,
        key: str,
        name: str,
        *,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        tags: list[str] | None = None,
        parent: Span | None = None,
    ) -> Span:
        """Open (or return the already-open) logical span that groups several graph nodes."""
        with self._lock:
            existing = self._phases.get(key)
            if existing is not None and not existing.ended:
                return existing
        span = self.start_span(
            name,
            parent=parent or self.root_span(),
            inputs=inputs,
            metadata=metadata,
            tags=tags,
        )
        with self._lock:
            self._phases[key] = span
        return span

    def phase(self, key: str) -> Span | None:
        with self._lock:
            span = self._phases.get(key)
        if span is None or span.ended:
            return None
        return span

    def end_phase(
        self,
        key: str,
        *,
        outputs: dict[str, Any] | None = None,
        error: str | None = None,
        status: str | None = None,
    ) -> None:
        with self._lock:
            span = self._phases.pop(key, None)
        if span is not None:
            span.end(outputs=outputs, error=error, status=status)

    def end_open_phases(self, *, status: str) -> None:
        with self._lock:
            open_spans = list(self._phases.values())
            self._phases = {}
        for span in open_spans:
            span.end(status=status)

    # ------------------------------------------------------------------- notes
    def note(self, key: str, value: Any) -> None:
        """In-process hand-off between nodes (e.g. why the next review round runs)."""
        with self._lock:
            self._notes[key] = value

    def take_note(self, key: str) -> Any:
        with self._lock:
            return self._notes.pop(key, None)

    # ------------------------------------------------------------------ events
    def guardrail_event(self, guardrail: str, details: dict[str, Any]) -> None:
        """Explicit event whenever runtime guardrails block an operation."""
        self.stats.record_guardrail(guardrail)
        metadata = {"guardrail": guardrail, "blocked": True, **details}
        name = f"Guardrail Blocked: {guardrail}"
        current = _CURRENT_SPAN.get()
        parent = current if current is not None and current.tracer is self else self._root
        if parent is None:
            self._emit_sink("guardrail_blocked", name, metadata, "WARNING")
            return
        parent.event(name, metadata, jsonl_event_type="guardrail_blocked", severity="WARNING")

    # ------------------------------------------------------------ finalization
    def correlation_context(
        self,
        *,
        analysis_id: str,
        thread_id: str,
        previous: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Checkpoint-safe correlation record linking SQLite state to trace ids."""
        ctx: dict[str, Any] = dict(previous or {})
        root = self._root
        ctx["analysis_id"] = analysis_id
        ctx["thread_id"] = thread_id
        ctx["trace_content_mode"] = self.settings.content_mode
        ctx["tracing_status"] = self.status
        if self.stats.snapshot().get("export_errors"):
            ctx["tracing_failure"] = "langsmith_export_failed"
        if root is not None:
            ctx.setdefault("root_trace_id", root.trace_id)
            ctx.setdefault("root_run_id", root.span_id)
            ctx["latest_trace_id"] = root.trace_id
            ctx["latest_run_id"] = root.span_id
            trace_ids = list(ctx.get("trace_ids") or [])
            if root.trace_id not in trace_ids:
                trace_ids.append(root.trace_id)
            ctx["trace_ids"] = trace_ids
            ctx["exported_to_langsmith"] = bool(ctx.get("exported_to_langsmith")) or root.exported
            if root.exported:
                ctx["langsmith_project"] = self.settings.project
        return ctx

    def finish(
        self,
        final_state: Any | None = None,
        *,
        status: str = "completed",
        error: str | None = None,
        final: bool = True,
    ) -> dict[str, Any] | None:
        """Close open phases, attach deterministic metrics, end the root run."""
        with self._lock:
            if self._finished:
                return self.last_metrics
            self._finished = True
        metrics: dict[str, Any] | None = None
        try:
            self.end_open_phases(
                status="interrupted" if status.startswith("interrupted") else "incomplete"
            )
            if final_state is not None:
                from contract_analysis.observability.metrics import compute_deterministic_metrics

                metrics = compute_deterministic_metrics(final_state, stats=self.stats)
                metrics["is_final"] = final
        except Exception as exc:  # noqa: BLE001
            self.on_export_error(exc)
        self.last_metrics = metrics
        root = self._root
        if root is None:
            return metrics
        outputs: dict[str, Any] = {
            "analysis_status": status,
            "trace_stats": self.stats.snapshot(),
        }
        if metrics is not None:
            from contract_analysis.observability.metrics import flatten_metric_values

            outputs["deterministic_metrics"] = metrics
            root.add_metadata({"metrics_final": final, **flatten_metric_values(metrics)})
        root.end(outputs=outputs, error=error, status=status)
        if metrics is not None and final:
            self._submit_feedback(root, metrics)
        return metrics

    def _submit_feedback(self, root: Span, metrics: dict[str, Any]) -> None:
        if not self.enabled or not root.exported:
            return
        from contract_analysis.observability.metrics import feedback_items

        client = self._client
        for item in feedback_items(metrics):
            self._guard(
                lambda item=item: client.create_feedback(
                    run_id=root.span_id,
                    trace_id=root.trace_id,
                    key=item["key"],
                    score=item["score"],
                    value=item["value"],
                    comment=item["comment"],
                    source_info={"source": "deterministic_metrics", "llm_judge": False},
                )
            )

    def flush(self, timeout: float = 10.0) -> None:
        client = self._client
        if not self.enabled or client is None:
            return
        flush = getattr(client, "flush", None)
        if callable(flush):
            self._guard(lambda: flush(timeout=timeout))


# ---------------------------------------------------------------- module API
_DETACHED = AnalysisTracer.disabled()


def current_span() -> Span | None:
    return _CURRENT_SPAN.get()


@contextlib.contextmanager
def activate(span: Span | None) -> Iterator[Span | None]:
    if span is None:
        yield None
        return
    token = _CURRENT_SPAN.set(span)
    try:
        yield span
    finally:
        _reset(token)


@contextlib.contextmanager
def child_span(
    name: str,
    *,
    run_type: str = "chain",
    inputs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> Iterator[Span]:
    """Child of the current span; a detached local span when no trace is active."""
    parent = _CURRENT_SPAN.get()
    tracer = parent.tracer if parent is not None else _DETACHED
    with tracer.span(
        name,
        parent=parent if parent is not None else tracer.start_span("detached"),
        run_type=run_type,
        inputs=inputs,
        metadata=metadata,
        tags=tags,
    ) as span:
        yield span


def record_event(
    name: str,
    metadata: dict[str, Any] | None = None,
    *,
    jsonl_event_type: str = "trace_event",
    severity: str = "INFO",
) -> None:
    """Attach a decision/event to the current span; no-op outside a trace."""
    parent = _CURRENT_SPAN.get()
    if parent is None:
        return
    try:
        parent.event(name, metadata, jsonl_event_type=jsonl_event_type, severity=severity)
    except Exception:  # noqa: BLE001
        parent.tracer.stats.record_internal_error()


def record_tool_rejection(
    tool: str, reason: str, *, task_id: str | None, error_category: str | None = None
) -> None:
    """Tool call refused (permissions, argument validation, budget) or failed."""
    parent = _CURRENT_SPAN.get()
    if parent is None:
        return
    parent.tracer.stats.record_tool_rejection()
    record_event(
        "Tool Call Rejected",
        {"tool": tool, "reason": reason, "task_id": task_id, "error_category": error_category},
        severity="WARNING",
    )


def current_correlation() -> dict[str, str]:
    span = _CURRENT_SPAN.get()
    if span is None:
        return {}
    return span.correlation()


@contextlib.contextmanager
def disable_langchain_autotracing() -> Iterator[None]:
    """Turn off LangChain/LangGraph callback tracing (env-driven) in this context."""
    try:
        from langsmith.run_helpers import tracing_context
    except Exception:  # noqa: BLE001
        yield
        return
    with tracing_context(enabled=False):
        yield
