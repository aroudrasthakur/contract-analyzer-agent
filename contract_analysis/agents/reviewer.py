"""One-invocation contract review agent. The graph is the loop."""

from __future__ import annotations

import inspect
from typing import Any

from contract_analysis.agents.review_business import (
    format_business_errors,
    is_correction_turn,
    validate_review_business,
)
from contract_analysis.agents.review_context import (
    has_accepted_review_baseline,
    prepare_review_messages,
)
from contract_analysis.agents.review_parse import (
    coverage_gaps,
    current_schema_fingerprint,
    materialize_review,
    parse_review_draft,
)
from contract_analysis.agents.review_schemas import ReviewAgentResult, ReviewTurnKind
from contract_analysis.core.models import (
    ConversationMessage,
    Document,
    ExecutionMetrics,
    FindingStatus,
    HumanResolutionStatus,
    ReviewTurn,
    ToolCall,
    Verdict,
    current_semantic_verification,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.tools.review import review_tool_schemas

_TRANSPORT_FAILURES = {
    "refusal": "provider refused to produce a structured review",
    "incomplete": "provider truncated the structured review or stopped for content filtering",
    "empty": "provider returned empty content without tool calls",
}


def _purpose_for_state(state: ReviewState) -> str:
    context = state.get("observability_context") or {}
    if isinstance(context, dict) and context.get("human_requires_reassessment"):
        return "human_reassessment"
    feedback = (state.get("validation_feedback") or "").strip()
    if feedback:
        upper = feedback.upper()
        if "STRUCTURED OUTPUT PARSING FAILURE" in upper or "SCHEMA VALIDATION" in upper:
            return "schema_repair"
        if "BUSINESS VALIDATION" in upper:
            return "business_correction"
        if "SEMANTIC_REASSESSMENT" in upper or "UNSUPPORTED_CONCLUSION" in upper:
            return "semantic_correction"
        return "business_correction"
    messages = list(state.get("messages") or [])
    if messages and messages[-1].role == "tool":
        return "tool_continuation"
    verification = state.get("verification_results") or {}
    if any(
        getattr(item, "verdict", None) in {Verdict.UNSUPPORTED, Verdict.PARTIALLY_SUPPORTED}
        for item in verification.values()
    ):
        return "semantic_correction"
    findings = state.get("findings") or {}
    if any(
        record.current.status == FindingStatus.UNVERIFIED
        or record.current.verification_status == Verdict.UNSUPPORTED
        for record in findings.values()
    ):
        return "semantic_correction"
    if not has_accepted_review_baseline(state):
        return "initial_review"
    return "semantic_correction"


def _request_kind_for_purpose(purpose: str) -> str:
    if purpose == "tool_continuation":
        return "continuation"
    if purpose in {"schema_repair", "business_correction", "semantic_correction"}:
        return "repair"
    if purpose == "human_reassessment":
        return "reassessment"
    return "initial"


def _triggering_issue(state: ReviewState) -> str | None:
    issues = state.get("validation_issues") or {}
    open_ids = [
        issue.issue_id
        for issue in issues.values()
        if not str(issue.explanation).startswith("Resolved:")
    ]
    if open_ids:
        return ",".join(sorted(open_ids)[:8])
    feedback = (state.get("validation_feedback") or "").strip()
    return feedback.splitlines()[0][:160] if feedback else None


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
    iteration: int | None,
    previous_response_id: str | None = None,
    prompt_cache_key: str | None = None,
    validation_issue: str | None = None,
) -> ReviewTurn:
    kwargs: dict[str, Any] = {"model": model_name, "tools": tools}
    try:
        signature = inspect.signature(model.complete)
        accepts_var_kw = any(
            parameter.kind == inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        if "purpose" in signature.parameters or accepts_var_kw:
            kwargs["purpose"] = purpose
        if "iteration" in signature.parameters or accepts_var_kw:
            kwargs["iteration"] = iteration
        if "request_kind" in signature.parameters or accepts_var_kw:
            kwargs["request_kind"] = _request_kind_for_purpose(purpose)
        if previous_response_id and (
            "previous_response_id" in signature.parameters or accepts_var_kw
        ):
            kwargs["previous_response_id"] = previous_response_id
        if prompt_cache_key and ("prompt_cache_key" in signature.parameters or accepts_var_kw):
            kwargs["prompt_cache_key"] = prompt_cache_key
        if validation_issue and (
            "validation_issue" in signature.parameters or accepts_var_kw
        ):
            kwargs["validation_issue"] = validation_issue
    except (TypeError, ValueError):
        pass
    return await model.complete(messages, **kwargs)


def _merged_coverage_gaps(state: ReviewState, materialized: dict[str, Any]) -> list[str]:
    applicability = {
        item.rule_id: item for item in (state.get("rule_applicability") or {}).values()
    }
    for item in materialized.get("rule_applicability") or []:
        applicability[item.rule_id] = item
    outcomes = {item.rule_id: item for item in (state.get("rule_outcomes") or {}).values()}
    for item in materialized.get("rule_outcomes") or []:
        outcomes[item.rule_id] = item
    return coverage_gaps(
        applicability=list(applicability.values()),
        outcomes=list(outcomes.values()),
    )


def _verification_map(verification_results: list | dict | None) -> dict:
    if not verification_results:
        return {}
    if isinstance(verification_results, dict):
        return verification_results
    return {
        item.finding_id: item
        for item in verification_results
        if getattr(item, "finding_id", None)
    }


def _investigation_ids(findings: list, verification_results: list | dict | None = None) -> list[str]:
    ids: list[str] = []
    results = _verification_map(verification_results)
    for finding in findings:
        if finding.status == FindingStatus.AMBIGUOUS:
            continue
        if finding.human_resolution == HumanResolutionStatus.PENDING:
            continue
        if any("?" in item for item in finding.missing_information if str(item).strip()):
            continue
        verdict = current_semantic_verification(finding, results)
        if finding.status == FindingStatus.UNVERIFIED:
            ids.append(finding.finding_id)
        elif verdict in {Verdict.UNSUPPORTED, Verdict.PARTIALLY_SUPPORTED}:
            ids.append(finding.finding_id)
    return ids


def _human_ids(findings: list) -> list[str]:
    ids: list[str] = []
    for finding in findings:
        if finding.human_resolution in {
            HumanResolutionStatus.ACCEPTED,
            HumanResolutionStatus.PROVIDED,
            HumanResolutionStatus.UNRESOLVED,
        }:
            continue
        if finding.human_resolution == HumanResolutionStatus.PENDING:
            ids.append(finding.finding_id)
            continue
        if any("?" in item for item in finding.missing_information if str(item).strip()):
            ids.append(finding.finding_id)
    return ids


def _classify_kind(
    *,
    draft_status: str,
    corrected: bool,
    needs_investigation: bool,
    needs_human: bool,
    coverage_gaps: list[str],
    review_complete: bool,
) -> ReviewTurnKind:
    status = (draft_status or "").strip().lower()
    if status == "complete" and not coverage_gaps and not needs_human and not needs_investigation:
        return ReviewTurnKind.COMPLETE
    if corrected:
        return ReviewTurnKind.CORRECTED_REVIEW
    if needs_human or status == "needs_human":
        return ReviewTurnKind.NEEDS_HUMAN
    if needs_investigation or status == "needs_investigation" or coverage_gaps:
        return ReviewTurnKind.NEEDS_INVESTIGATION
    if review_complete:
        return ReviewTurnKind.COMPLETE
    return ReviewTurnKind.REVIEW_DRAFT


def _record_schema_outcome(
    instrumentation: Any | None,
    *,
    outcome: str,
    iteration: int | None,
    model_name: str,
    error_category: str | None = None,
    field_paths: list[str] | None = None,
    error_count: int | None = None,
) -> None:
    if instrumentation is None:
        return
    with instrumentation.structured_output_validation(iteration=iteration) as span:
        instrumentation.record_structured_output_outcome(
            span,
            outcome=outcome,
            error_category=error_category,
            schema_fingerprint=current_schema_fingerprint(),
            model=model_name,
            iteration=iteration,
            field_paths=field_paths,
            error_count=error_count,
        )


def _parse_error_result(
    *,
    assistant: ConversationMessage,
    messages: list[ConversationMessage],
    parse_error: str,
    metrics: ExecutionMetrics | None,
    purpose: str,
    provider_response_id: str | None = None,
) -> ReviewAgentResult:
    business = parse_error.startswith("structured review output failed business validation")
    feedback = (
        (
            "STRUCTURED OUTPUT BUSINESS VALIDATION FAILURE\n"
            f"{parse_error}\n"
            "Repair each named field. For an excluded rule, give a positive scope "
            "reason or mark the rule applicable and review it."
        )
        if business
        else (
            "STRUCTURED OUTPUT PARSING FAILURE\n"
            f"{parse_error}\n"
            "Return a StructuredReview object that satisfies the required schema, or tool calls."
        )
    )
    return ReviewAgentResult(
        kind=ReviewTurnKind.PARSE_ERROR,
        message=assistant,
        messages=messages,
        parse_error=parse_error,
        validation_feedback=feedback,
        execution_metrics=metrics,
        request_purpose=purpose,
        provider_response_id=provider_response_id,
    )


def _provider_response_id(model: Any) -> str | None:
    value = str(getattr(model, "last_response_id", "") or "").strip()
    return value or None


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
        purpose = _purpose_for_state({**state, "messages": messages})
        metrics_before = state.get("execution_metrics")
        resolved_iteration = iteration
        if resolved_iteration is None and isinstance(metrics_before, ExecutionMetrics):
            resolved_iteration = metrics_before.review_iterations + 1
        context = state.get("observability_context") or {}
        previous_response_id = None
        if isinstance(context, dict):
            previous_response_id = str(context.get("previous_response_id") or "") or None

        try:
            turn = await _complete_once(
                self._model,
                messages,
                model_name=self._model_name,
                tools=review_tool_schemas(),
                purpose=purpose,
                iteration=resolved_iteration,
                previous_response_id=previous_response_id,
                prompt_cache_key=str(state.get("analysis_id") or "") or None,
                validation_issue=_triggering_issue(state),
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
                provider_response_id=_provider_response_id(self._model),
            )

        assistant = turn.message
        provider_response_id = _provider_response_id(self._model)
        if assistant.role != "assistant":
            assistant = ConversationMessage(
                role="assistant",
                content=assistant.content,
                tool_calls=list(assistant.tool_calls or turn.tool_calls),
                provider_items=list(assistant.provider_items),
            )
        full_messages = [*messages, assistant]
        metrics = _metrics_from(self._model, self._instrumentation, state)

        tool_calls = list(turn.tool_calls or assistant.tool_calls)
        if tool_calls:
            if not assistant.tool_calls:
                assistant = assistant.model_copy(update={"tool_calls": tool_calls})
                full_messages = [*messages, assistant]
            _record_schema_outcome(
                self._instrumentation,
                outcome="tool_calls",
                iteration=resolved_iteration,
                model_name=self._model_name,
            )
            return ReviewAgentResult(
                kind=ReviewTurnKind.TOOL_CALLS,
                message=assistant,
                messages=full_messages,
                tool_calls=tool_calls,
                pending_tool_calls=tool_calls,
                execution_metrics=metrics,
                request_purpose=purpose,
                provider_response_id=provider_response_id,
            )

        transport = getattr(self._model, "last_transport_outcome", None)
        if transport in _TRANSPORT_FAILURES:
            parse_error = _TRANSPORT_FAILURES[transport]
            _record_schema_outcome(
                self._instrumentation,
                outcome=str(transport),
                iteration=resolved_iteration,
                model_name=self._model_name,
                error_category="structured_output_transport",
                error_count=1,
            )
            return _parse_error_result(
                assistant=assistant,
                messages=full_messages,
                parse_error=parse_error,
                metrics=metrics,
                purpose=purpose,
                provider_response_id=provider_response_id,
            )

        draft, parse_error = parse_review_draft(assistant.content)
        if draft is None:
            field_paths = []
            if parse_error:
                field_paths = [
                    line.split(":", 1)[0]
                    for line in parse_error.splitlines()[1:]
                    if ":" in line
                ]
            _record_schema_outcome(
                self._instrumentation,
                outcome="invalid_review",
                iteration=resolved_iteration,
                model_name=self._model_name,
                error_category="structured_output_validation",
                field_paths=field_paths,
                error_count=max(len(field_paths), 1),
            )
            return _parse_error_result(
                assistant=assistant,
                messages=full_messages,
                parse_error=parse_error or "unable to parse review output",
                metrics=metrics,
                purpose=purpose,
                provider_response_id=provider_response_id,
            )

        business_errors = validate_review_business(draft, state)
        if business_errors:
            _record_schema_outcome(
                self._instrumentation,
                outcome="business_failure",
                iteration=resolved_iteration,
                model_name=self._model_name,
                error_category="structured_output_business",
                field_paths=[item.split(":", 1)[0] for item in business_errors],
                error_count=len(business_errors),
            )
            return _parse_error_result(
                assistant=assistant,
                messages=full_messages,
                parse_error=format_business_errors(business_errors),
                metrics=metrics,
                purpose=purpose,
                provider_response_id=provider_response_id,
            )

        try:
            materialized = materialize_review(draft, document)
        except Exception as exc:  # noqa: BLE001 - invalid internal Finding is a business failure
            parse_error = f"structured review output failed materialization: {exc}"
            _record_schema_outcome(
                self._instrumentation,
                outcome="business_failure",
                iteration=resolved_iteration,
                model_name=self._model_name,
                error_category="structured_output_business",
                error_count=1,
            )
            return _parse_error_result(
                assistant=assistant,
                messages=full_messages,
                parse_error=parse_error,
                metrics=metrics,
                purpose=purpose,
                provider_response_id=provider_response_id,
            )

        _record_schema_outcome(
            self._instrumentation,
            outcome="valid_review",
            iteration=resolved_iteration,
            model_name=self._model_name,
        )
        findings = materialized["findings"]
        coverage = _merged_coverage_gaps(state, materialized)
        investigation_ids = _investigation_ids(
            findings, materialized.get("verification_results")
        )
        human_ids = _human_ids(findings)
        questions = [q for q in draft.human_review_questions if str(q).strip()]
        for finding in findings:
            for item in finding.missing_information:
                if item not in questions and "?" in item:
                    questions.append(item)
        status = draft.review_status.value
        needs_human = bool(
            draft.needs_human_judgment
            or human_ids
            or questions
            or status == "needs_human"
        )
        needs_investigation = bool(
            investigation_ids
            or coverage
            or status == "needs_investigation"
            or (draft.needs_additional_investigation and status != "complete")
        )
        review_complete = status == "complete" and not coverage and not needs_investigation
        corrected = bool((state.get("validation_feedback") or "").strip()) or is_correction_turn(state)
        kind = _classify_kind(
            draft_status=status,
            corrected=corrected and bool((state.get("validation_feedback") or "").strip()),
            needs_investigation=needs_investigation,
            needs_human=needs_human,
            coverage_gaps=coverage,
            review_complete=review_complete,
        )
        if self._instrumentation is not None and materialized["verification_results"]:
            counts = {verdict: 0 for verdict in Verdict}
            for item in materialized["verification_results"]:
                counts[item.verdict] = counts.get(item.verdict, 0) + 1
            self._instrumentation.record_semantic_review(
                supported=counts.get(Verdict.SUPPORTED, 0),
                partially_supported=counts.get(Verdict.PARTIALLY_SUPPORTED, 0),
                unsupported=counts.get(Verdict.UNSUPPORTED, 0),
                ambiguous=counts.get(Verdict.AMBIGUOUS, 0),
            )
        return ReviewAgentResult(
            kind=kind,
            message=assistant,
            messages=full_messages,
            findings=findings,
            classification=materialized["classification"],
            rule_applicability=materialized["rule_applicability"],
            rule_outcomes=materialized["rule_outcomes"],
            verification_results=materialized["verification_results"],
            needs_additional_investigation=needs_investigation,
            needs_human_judgment=needs_human,
            review_complete=review_complete and not needs_human,
            human_review_questions=questions,
            investigation_finding_ids=investigation_ids,
            human_review_finding_ids=human_ids,
            coverage_gaps=coverage,
            execution_metrics=metrics,
            request_purpose=purpose,
            provider_response_id=provider_response_id,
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
