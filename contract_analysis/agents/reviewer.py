"""One-invocation contract review agent. The graph is the loop."""

from __future__ import annotations

import inspect
import json
from typing import Any

from contract_analysis.agents.review_context import prepare_review_messages
from contract_analysis.agents.review_parse import (
    materialize_investigation,
    materialize_review,
    materialize_targeted,
    parse_structured_response,
)
from contract_analysis.agents.review_schemas import (
    InvestigationResponse,
    ReviewAgentResult,
    ReviewResponse,
    ReviewTurnKind,
    TargetedReviewResponse,
)
from contract_analysis.core.models import (
    ConversationMessage,
    Document,
    ExecutionMetrics,
    ReviewTurn,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.tools.review import review_tool_schemas
from contract_analysis.validation.criterion_coverage import missing_criterion_ids


def _schema_for_state(state: ReviewState) -> str:
    return str((state.get("observability_context") or {}).get("response_schema") or "ReviewResponse")


def _purpose_for_state(state: ReviewState) -> str:
    schema = _schema_for_state(state)
    if schema == "TargetedReviewResponse":
        return "repair"
    if schema == "InvestigationResponse":
        if (state.get("observability_context") or {}).get("human_requires_reassessment"):
            return "human_clarification"
        return "investigation"
    if (state.get("validation_feedback") or "").strip():
        return "repair"
    return "initial_review"


def _metrics_from(model: Any, instrumentation: Any | None, state: ReviewState) -> ExecutionMetrics | None:
    collector = getattr(model, "collector", None)
    if collector is None and instrumentation is not None:
        collector = getattr(instrumentation, "collector", None)
    if collector is not None:
        snapshot = getattr(collector, "snapshot", None)
        if snapshot is not None and hasattr(snapshot, "to_execution_metrics"):
            return snapshot.to_execution_metrics()
    existing = state.get("execution_metrics")
    return existing if isinstance(existing, ExecutionMetrics) else None


async def _complete_once(
    model: Any,
    messages: list[ConversationMessage],
    *,
    model_name: str,
    tools: list[dict[str, object]],
    purpose: str,
    schema_name: str,
    iteration: int | None,
) -> ReviewTurn:
    kwargs: dict[str, Any] = {"model": model_name, "tools": tools}
    try:
        signature = inspect.signature(model.complete)
        if "schema_name" in signature.parameters:
            kwargs["schema_name"] = schema_name
        if "purpose" in signature.parameters:
            kwargs["purpose"] = purpose
        if "iteration" in signature.parameters:
            kwargs["iteration"] = iteration
        if "request_kind" in signature.parameters:
            kwargs["request_kind"] = "repair" if purpose == "repair" else "initial"
    except (TypeError, ValueError):
        pass
    return await model.complete(messages, **kwargs)


class ReviewAgent:
    """Single logical reviewer. Each call performs one model interaction."""

    def __init__(
        self,
        model: Any,
        *,
        model_name: str,
        instrumentation: Any | None = None,
    ) -> None:
        configured = (model_name or "").strip()
        if not configured:
            raise ValueError("CONTRACT_ANALYSIS_MODEL must not be empty")
        self._model = model
        self._model_name = configured
        self._instrumentation = instrumentation

    @property
    def model_name(self) -> str:
        return self._model_name

    async def invoke(
        self,
        state: ReviewState,
        *,
        document_metadata: dict[str, str] | None = None,
        iteration: int | None = None,
    ) -> ReviewAgentResult:
        document = state.get("document")
        if not isinstance(document, Document):
            raise ValueError("ReviewState.document is required")
        messages = prepare_review_messages(state, document_metadata=document_metadata)
        purpose = _purpose_for_state(state)
        schema_name = _schema_for_state(state)
        metrics_before = state.get("execution_metrics")
        resolved_iteration = iteration
        if resolved_iteration is None and isinstance(metrics_before, ExecutionMetrics):
            resolved_iteration = metrics_before.review_iterations + 1

        try:
            turn = await _complete_once(
                self._model,
                messages,
                model_name=self._model_name,
                tools=review_tool_schemas(),
                purpose=purpose,
                schema_name=schema_name,
                iteration=resolved_iteration,
            )
        except Exception as exc:  # noqa: BLE001 - graph needs a structured model failure
            error = f"{type(exc).__name__}: {exc}"
            assistant = ConversationMessage(role="assistant", content="")
            return ReviewAgentResult(
                kind=ReviewTurnKind.MODEL_ERROR,
                message=assistant,
                messages=[*messages, assistant],
                model_error=error,
                validation_feedback=f"MODEL FAILURE\n{error}",
                execution_metrics=_metrics_from(self._model, self._instrumentation, state),
                request_purpose=purpose,
                response_schema=schema_name,
            )

        assistant = turn.message
        if assistant.role != "assistant":
            assistant = ConversationMessage(
                role="assistant",
                content=assistant.content,
                tool_calls=list(assistant.tool_calls or turn.tool_calls),
            )
        full_messages = [*messages, assistant]
        metrics = _metrics_from(self._model, self._instrumentation, state)

        tool_calls = list(turn.tool_calls or assistant.tool_calls)
        if tool_calls:
            if not assistant.tool_calls:
                assistant = assistant.model_copy(update={"tool_calls": tool_calls})
                full_messages = [*messages, assistant]
            return ReviewAgentResult(
                kind=ReviewTurnKind.TOOL_CALLS,
                message=assistant,
                messages=full_messages,
                tool_calls=tool_calls,
                pending_tool_calls=tool_calls,
                execution_metrics=metrics,
                request_purpose=purpose,
                response_schema=schema_name,
            )

        if turn.response_problem:
            parsed, parse_error = None, turn.response_problem
        else:
            parsed, parse_error = parse_structured_response(assistant.content, schema_name=schema_name)
        if parsed is None:
            feedback = (
                "STRUCTURED OUTPUT PARSING FAILURE\n"
                f"{parse_error or 'unable to parse review output'}\n"
                "Return valid structured JSON for the requested schema or tool calls."
            )
            return ReviewAgentResult(
                kind=ReviewTurnKind.PARSE_ERROR,
                message=assistant,
                messages=full_messages,
                parse_error=parse_error,
                validation_feedback=feedback,
                execution_metrics=metrics,
                request_purpose=purpose,
                response_schema=schema_name,
            )

        existing = state.get("verified_evidence") or {}
        if isinstance(parsed, ReviewResponse):
            materialized = materialize_review(parsed, document)
            kind = ReviewTurnKind.REVIEW_DRAFT
        elif isinstance(parsed, TargetedReviewResponse):
            materialized = materialize_targeted(parsed, document, existing)
            kind = ReviewTurnKind.CORRECTED_REVIEW
        elif isinstance(parsed, InvestigationResponse):
            materialized = materialize_investigation(parsed, document, existing)
            kind = ReviewTurnKind.NEEDS_INVESTIGATION
        else:
            materialized = {}
            kind = ReviewTurnKind.PARSE_ERROR

        coverage = dict(state.get("criterion_coverage") or {})
        gaps = missing_criterion_ids(coverage) if coverage else []
        extra = {
            "materialized": {
                key: value
                for key, value in materialized.items()
                if key not in {"findings", "classification", "rule_applicability", "rule_outcomes"}
            },
            "validation_errors": list(materialized.get("validation_errors") or []),
        }
        stored = ConversationMessage(
            role="assistant",
            content=json.dumps(
                {
                    "status": "recorded",
                    "schema": schema_name,
                    "assessment_count": len(materialized.get("criterion_assessments") or []),
                    "finding_count": len(materialized.get("findings") or []),
                    "validation_error_count": len(materialized.get("validation_errors") or []),
                },
                separators=(",", ":"),
            ),
        )
        # #region agent log
        try:
            import time as _time_dbg
            with open(r"c:\Users\aroud\OneDrive\Documents\GitHub\Website\contract-analyzer-agent\.cursor\debug-ad57b3.log", "a", encoding="utf-8") as _f:
                _f.write(json.dumps({"sessionId": "ad57b3", "hypothesisId": "A", "location": "reviewer.py:invoke", "message": "assistant message compaction", "data": {"schema": schema_name, "raw_chars": len(assistant.content or ""), "stored_chars": len(stored.content or ""), "assessment_count": len(materialized.get("criterion_assessments") or []), "finding_count": len(materialized.get("findings") or [])}, "timestamp": int(_time_dbg.time() * 1000)}) + "\n")
        except Exception:
            pass
        # #endregion
        return ReviewAgentResult(
            kind=kind,
            message=stored,
            messages=[*messages, stored],
            findings=list(materialized.get("findings") or []),
            classification=materialized.get("classification"),
            rule_applicability=list(materialized.get("rule_applicability") or []),
            rule_outcomes=list(materialized.get("rule_outcomes") or []),
            verification_results=list(materialized.get("verification_results") or []),
            coverage_gaps=gaps,
            execution_metrics=metrics,
            request_purpose=purpose,
            response_schema=schema_name,
            extra=extra,
            validation_feedback="\n".join(materialized.get("validation_errors") or []),
        )


async def invoke_review_agent(
    state: ReviewState,
    *,
    model: Any,
    model_name: str,
    instrumentation: Any | None = None,
    document_metadata: dict[str, str] | None = None,
    iteration: int | None = None,
) -> ReviewAgentResult:
    agent = ReviewAgent(model, model_name=model_name, instrumentation=instrumentation)
    return await agent.invoke(
        state,
        document_metadata=document_metadata,
        iteration=iteration,
    )
