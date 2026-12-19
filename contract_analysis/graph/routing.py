"""Explicit conditional routing for the single-reviewer graph."""

from __future__ import annotations

import hashlib
from typing import Literal

from contract_analysis.core.models import AnalysisRunStatus, RoutingAction, RoutingDecision, ToolCall
from contract_analysis.core.state import ReviewState
from contract_analysis.human_review.prepare import pending_review_items
from contract_analysis.tools.review import (
    REVIEW_CALCULATOR_OPERATIONS,
    REVIEW_TOOL_NAMES,
    TOOL_CALCULATE,
    TOOL_FIND_EXACT_TEXT,
    TOOL_LOOKUP_PAGE,
)
from contract_analysis.validation.criterion_coverage import (
    mandatory_rule_marked_inapplicable,
    missing_criterion_ids,
    incomplete_criterion_ids,
    open_ended_incomplete,
)
from contract_analysis.validation.escalation import evaluate_escalation, investigation_is_authorized

MAX_TARGETED_ROUNDS = 2
MAX_BATCH_TARGETED_ROUNDS = 5
CRITERION_BATCH_SIZE = 32
MAX_AUTONOMOUS_MODEL_CALLS = 6


def _ctx(state: ReviewState) -> dict:
    value = state.get("observability_context") or {}
    return value if isinstance(value, dict) else {}


def _failed(state: ReviewState) -> bool:
    return state.get("run_status") == AnalysisRunStatus.FAILED


def budget_exhausted(state: ReviewState) -> bool:
    calls = int(state.get("autonomous_model_calls") or 0)
    rounds = int(state.get("targeted_rounds") or 0)
    batched = bool(state.get("classification") or state.get("criterion_assessments")) and (
        _ctx(state).get("criterion_batch_mode") or len(incomplete_criterion_ids(state)) > CRITERION_BATCH_SIZE
    )
    limit = MAX_BATCH_TARGETED_ROUNDS if batched else MAX_TARGETED_ROUNDS
    return (calls >= MAX_AUTONOMOUS_MODEL_CALLS or rounds >= limit
            or (batched and int(_ctx(state).get("consecutive_parse_errors") or 0) >= 2))


def deficiency_signature(state: ReviewState) -> str:
    coverage = state.get("criterion_coverage") or {}
    missing = ",".join(incomplete_criterion_ids(state))
    issues = ",".join(
        sorted(
            issue.issue_id
            for issue in (state.get("validation_issues") or {}).values()
            if not str(issue.explanation).startswith("Resolved:")
        )
    )
    parse_error = str(_ctx(state).get("last_review_kind") or "")
    payload = f"{missing}|{issues}|{parse_error}|{state.get('open_ended_review_status')}|{sorted(_ctx(state).get('validation_errors') or [])}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def authorize_tool_call(call: ToolCall, state: ReviewState) -> tuple[bool, str]:
    if call.name not in REVIEW_TOOL_NAMES:
        return False, "UNKNOWN_TOOL"
    existing = state.get("tool_results") or {}
    if call.tool_call_id in existing:
        return False, "TOOL_RESULT_ALREADY_AVAILABLE"
    args = call.arguments or {}
    document = state.get("document")
    if call.name == TOOL_LOOKUP_PAGE:
        page_number = args.get("page_number")
        if not isinstance(page_number, int) or page_number < 1:
            return False, "INVALID_PAGE_NUMBER"
        if document is not None and page_number > document.page_count:
            return False, "PAGE_OUT_OF_RANGE"
    elif call.name == TOOL_FIND_EXACT_TEXT:
        query = str(args.get("query") or "").strip()
        if not query:
            return False, "EMPTY_QUERY"
    elif call.name == TOOL_CALCULATE:
        operation = str(args.get("operation") or "")
        if operation not in REVIEW_CALCULATOR_OPERATIONS:
            return False, "UNKNOWN_CALCULATOR_OPERATION"
        if not isinstance(args.get("operands"), dict):
            return False, "INVALID_CALCULATOR_OPERANDS"
    return True, "AUTHORIZED"


def authorized_tool_calls(state: ReviewState) -> list[ToolCall]:
    authorized: list[ToolCall] = []
    for call in state.get("pending_tool_calls") or []:
        ok, _reason = authorize_tool_call(call, state)
        if ok:
            authorized.append(call)
    return authorized


def choose_route(state: ReviewState) -> RoutingDecision:
    """Deterministic routing decision with explicit reason codes."""
    history = list(state.get("repair_history") or [])
    if _failed(state) or _ctx(state).get("ingestion_failed") or _ctx(state).get("unsupported_input"):
        return RoutingDecision(
            action=RoutingAction.FAIL_ANALYSIS,
            reason_codes=["TECHNICAL_FAILURE"],
            repair_history=history,
        )

    tools = authorized_tool_calls(state)
    if tools:
        if int(state.get("autonomous_model_calls") or 0) >= MAX_AUTONOMOUS_MODEL_CALLS:
            return RoutingDecision(
                action=RoutingAction.GENERATE_REPORT,
                reason_codes=["MODEL_CALL_BUDGET_EXHAUSTED", "INCOMPLETE_RECORDED"],
                repair_history=history,
                remaining_unresolved_issues=["tool continuation blocked by model-call budget"],
            )
        return RoutingDecision(
            action=RoutingAction.EXECUTE_TOOLS,
            reason_codes=["AUTHORIZED_TOOL_CALL"],
            required_tool_requests=[call.tool_call_id for call in tools],
            repair_history=history,
        )

    coverage = state.get("criterion_coverage") or {}
    missing = incomplete_criterion_ids(state)
    # External business context cannot be recovered by repeating document review.
    escalation = evaluate_escalation(state)
    external_ids = set(escalation.related_criterion_ids) if "UNRESOLVED_MATERIAL_APPLICABILITY" in escalation.reason_codes else set()
    decided_ids = {
        cid for rid in (state.get("human_decisions") or {})
        for cid in getattr((state.get("human_review_items") or {}).get(rid), "related_criterion_ids", [])
        if getattr((state.get("criterion_assessments") or {}).get(cid), "applicability", None) == "UNKNOWN"
    }
    blocked_rules = set(mandatory_rule_marked_inapplicable(coverage))
    blocked_criteria = {
        cid for cid, entry in coverage.items() if entry.rule_id in blocked_rules
    }
    repair_ids = sorted((set(missing) | blocked_criteria) - external_ids - decided_ids)
    open_gap = open_ended_incomplete(state)
    invalid = [
        issue
        for issue in (state.get("validation_issues") or {}).values()
        if not str(issue.explanation).startswith("Resolved:")
    ]
    parse_error = _ctx(state).get("last_review_kind") == "parse_error"
    validation_errors = list(_ctx(state).get("validation_errors") or [])
    evidence_failures = [
        issue.issue_id
        for issue in invalid
        if issue.issue_type.value == "INVALID_CITATION"
    ]
    signature = deficiency_signature(state)
    repeated = signature in history
    verification_failures = [
        issue for issue in invalid if issue.issue_type.value == "UNSUPPORTED_CONCLUSION"
        and issue.finding_id and (state.get("findings") or {}).get(issue.finding_id)
        and state["findings"][issue.finding_id].current.status.value not in {"UNVERIFIED", "CLEAR"}
    ]
    correctable = bool(repair_ids or parse_error or evidence_failures or verification_failures or validation_errors or open_gap)
    # A malformed response did not actually perform the requested correction.
    # Give it the remaining bounded retry budget, even if the same schema error
    # occurs twice. Non-progressing valid responses still stop early.
    if correctable and not budget_exhausted(state) and (parse_error or not repeated):
        previous = state.get("routing_decision") if parse_error else None
        # Repeat the same bounded batch after malformed output; never replace
        # it with every outstanding criterion.
        if previous and previous.targeted_criterion_ids:
            repair_ids = sorted(set(previous.targeted_criterion_ids) & set(repair_ids))
        batched = len(repair_ids) > CRITERION_BATCH_SIZE or bool(_ctx(state).get("criterion_batch_mode"))
        repair_ids = repair_ids[:CRITERION_BATCH_SIZE]
        selected = set(repair_ids)
        target_findings = {issue.finding_id for issue in invalid if issue.finding_id and (
            not selected or issue.finding_id not in (state.get("findings") or {})
            or not state["findings"][issue.finding_id].current.related_criterion_ids
            or selected.intersection(state["findings"][issue.finding_id].current.related_criterion_ids)
        )}
        if previous:
            target_findings.update(previous.targeted_finding_ids)
        return RoutingDecision(
            action=RoutingAction.REPAIR_RESPONSE,
            reason_codes=["CORRECTABLE_DEFICIENCY"]
                + (["STRUCTURED_OUTPUT_PARSE_ERROR"] if parse_error else [])
                + (["MANDATORY_RULE_EXCLUSION"] if blocked_rules else [])
                + (["CRITERION_BATCH"] if batched and not (parse_error and not state.get("classification")) else []),
            targeted_criterion_ids=repair_ids,
            targeted_finding_ids=sorted(target_findings),
            repair_history=[*history, signature],
            remaining_unresolved_issues=[issue.explanation for issue in invalid if issue.finding_id in target_findings][:20] + (["Open-ended review incomplete"] if open_gap else []),
        )

    authorized_questions = []
    human_source_questions = []
    for request in state.get("investigation_requests") or []:
        ok, _code = investigation_is_authorized(request)
        source = str(getattr(getattr(request, "expected_source", None), "value", request.expected_source) or "")
        if ok:
            authorized_questions.append(request)
        elif source == "HUMAN":
            human_source_questions.append(request)
    if authorized_questions and not budget_exhausted(state) and not repeated:
        return RoutingDecision(
            action=RoutingAction.INVESTIGATE_TARGETED,
            reason_codes=["AUTHORIZED_INVESTIGATION"],
            targeted_criterion_ids=sorted(
                {
                    cid
                    for request in authorized_questions
                    for cid in (request.related_criterion_ids or [])
                }
            ),
            targeted_finding_ids=sorted({
                fid for fid, record in (state.get("findings") or {}).items()
                if any(ref in {fid, record.current.local_finding_reference}
                       for request in authorized_questions for ref in request.related_finding_references)
            }),
            repair_history=[*history, signature],
        )

    escalation = evaluate_escalation(state)
    if escalation.required or pending_review_items(state):
        return RoutingDecision(
            action=RoutingAction.REQUEST_HUMAN_REVIEW,
            reason_codes=escalation.reason_codes or ["PENDING_HUMAN_REVIEW"],
            targeted_criterion_ids=escalation.related_criterion_ids,
            targeted_finding_ids=escalation.related_finding_ids,
            repair_history=history,
        )

    incomplete = bool(
        missing
        or open_gap
        or mandatory_rule_marked_inapplicable(coverage)
        or evidence_failures
        or correctable
        or bool(authorized_questions)
        or bool(human_source_questions)
    )
    reasons = ["INCOMPLETE_RECORDED"] if incomplete else ["REVIEW_PROCESSED"]
    if parse_error:
        reasons.append("STRUCTURED_OUTPUT_PARSE_ERROR")
    if blocked_rules:
        reasons.append("MANDATORY_RULE_EXCLUSION")
    if repeated and incomplete:
        reasons.append("REPEATED_DEFICIENCY_SIGNATURE")
    if budget_exhausted(state) and incomplete:
        reasons.append("TARGETED_BUDGET_EXHAUSTED")
    return RoutingDecision(
        action=RoutingAction.GENERATE_REPORT,
        reason_codes=reasons,
        targeted_criterion_ids=sorted(set(missing) | blocked_criteria),
        repair_history=history,
        remaining_unresolved_issues=sorted(set(missing) | blocked_criteria)
            + [issue.explanation for issue in invalid if issue.issue_type.value == "INVALID_CITATION"]
            + (["Structured review response could not be parsed"] if parse_error else [])
            + (["Open-ended review incomplete"] if open_gap else []),
    )


def schema_for_action(action: RoutingAction, *, human_clarification: bool = False) -> str:
    if action == RoutingAction.REPAIR_RESPONSE:
        return "TargetedReviewResponse"
    if action == RoutingAction.INVESTIGATE_TARGETED or human_clarification:
        return "InvestigationResponse"
    return "ReviewResponse"


def route_after_parse(
    state: ReviewState,
) -> Literal["initialize_review", "generate_report"]:
    if _failed(state) or state.get("document") is None:
        return "generate_report"
    if _ctx(state).get("ingestion_failed"):
        return "generate_report"
    return "initialize_review"


def route_after_initialize(
    state: ReviewState,
) -> Literal["lookup_validated_cache", "generate_report"]:
    if _failed(state) or _ctx(state).get("unsupported_input"):
        return "generate_report"
    return "lookup_validated_cache"


def route_after_cache_lookup(
    state: ReviewState,
) -> Literal["load_validated_cache", "review_agent"]:
    if str(state.get("cache_status") or "") == "hit":
        return "load_validated_cache"
    return "review_agent"


def route_after_cache_load(
    state: ReviewState,
) -> Literal["prepare_human_review", "generate_report", "review_agent"]:
    if str(state.get("cache_status") or "") != "replay":
        return "review_agent"
    stored = str(_ctx(state).get("cache_route") or "")
    if stored in {"prepare_human_review", "generate_report"}:
        return stored  # type: ignore[return-value]
    if pending_review_items(state) or evaluate_escalation(state).required:
        return "prepare_human_review"
    return "generate_report"


def route_after_review_agent(
    state: ReviewState,
) -> Literal["execute_tools", "validate_review", "review_agent", "generate_report"]:
    if _failed(state) or state.get("run_status") == AnalysisRunStatus.INCOMPLETE:
        return "generate_report"
    decision = choose_route(state)
    if decision.action == RoutingAction.EXECUTE_TOOLS:
        return "execute_tools"
    if _ctx(state).get("last_review_kind") == "model_error":
        return "generate_report"
    return "validate_review"


def route_after_validate(
    state: ReviewState,
) -> Literal["review_agent", "prepare_human_review", "generate_report"]:
    stored = str(_ctx(state).get("validate_route") or "")
    if stored in {"review_agent", "prepare_human_review", "generate_report"}:
        return stored  # type: ignore[return-value]
    decision = choose_route(state)
    action = decision.action
    if action in {RoutingAction.REPAIR_RESPONSE, RoutingAction.INVESTIGATE_TARGETED}:
        return "review_agent"
    if action == RoutingAction.REQUEST_HUMAN_REVIEW:
        return "prepare_human_review"
    return "generate_report"


def route_after_prepare(
    state: ReviewState,
) -> Literal["human_review_interrupt", "generate_report"]:
    if pending_review_items(state):
        return "human_review_interrupt"
    return "generate_report"


def route_after_human_decisions(
    state: ReviewState,
) -> Literal["review_agent", "prepare_human_review", "human_review_interrupt", "generate_report", "validate_review"]:
    stored = str(_ctx(state).get("human_route") or "")
    if stored in {
        "review_agent",
        "prepare_human_review",
        "human_review_interrupt",
        "generate_report",
        "validate_review",
    }:
        return stored  # type: ignore[return-value]
    if _ctx(state).get("invalid_human_decision"):
        return "human_review_interrupt"
    if pending_review_items(state):
        return "prepare_human_review"
    return "validate_review"
