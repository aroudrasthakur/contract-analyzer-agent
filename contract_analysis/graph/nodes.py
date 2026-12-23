"""Nine review-graph nodes. Each node writes serializable ReviewState only."""

from __future__ import annotations

import hashlib
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import interrupt

from contract_analysis.agents.feedback import StructuredReviewFeedback
from contract_analysis.agents.review_context import seed_review_messages
from contract_analysis.agents.review_schemas import ReviewTurnKind
from contract_analysis.core.ids import stable_id
from contract_analysis.core.interfaces import UnsupportedContractError
from contract_analysis.core.models import (
    ARCHITECTURE_VERSION,
    AnalysisPhase,
    AnalysisRunStatus,
    Confidence,
    ContractClassification,
    ContractReport,
    ContractType,
    DecisionType,
    Document,
    ExecutionMetrics,
    ExtractionStatus,
    Finding,
    FindingStatus,
    HumanResolutionStatus,
    IssueType,
    OverallStatus,
    Page,
    ValidationIssue,
    Verdict,
)
from contract_analysis.core.state import ReviewState, initial_review_state, new_analysis_id
from contract_analysis.graph.repair import (
    REPAIR_STOP_MESSAGE,
    clear_repair_state,
    register_repair_attempt,
    validation_repair_text,
)
from contract_analysis.graph.routing import CORRECTABLE_ISSUE_TYPES, HUMAN_ISSUE_TYPES
from contract_analysis.graph.tracing import instrumentation_from_config
from contract_analysis.human_review.decisions import (
    HumanDecisionValidationError,
    apply_human_decisions,
)
from contract_analysis.human_review.prepare import pending_review_items, prepare_review_items
from contract_analysis.human_review.serialize import review_item_to_payload
from contract_analysis.ingestion.full_text import require_full_context
from contract_analysis.ingestion.parse_pdf import (
    ExtractionError,
    PdfParseError,
    parse_pdf_result,
    pdf_metadata_for,
)
from contract_analysis.observability.errors import is_graph_interrupt
from contract_analysis.reporting.llm_summary import rewrite_executive_summary
from contract_analysis.reporting.report import build_report
from contract_analysis.reporting.risks import aggregate_risks
from contract_analysis.rules.loader import load_operational_rulebook
from contract_analysis.rules.source import BundledRulebookSource
from contract_analysis.tools.calculator import Calculator, CalculatorError
from contract_analysis.validation.citations import (
    persist_exact_citation_matches,
    validate_review_citations,
)
from contract_analysis.validation.consistency import validate_review_consistency
from contract_analysis.validation.coverage import compute_coverage_metrics, validate_rule_coverage
from contract_analysis.validation.interpretation import (
    apply_interpretation_status,
    finding_materially_changed,
    needs_human_interpretation,
)
from contract_analysis.validation.metrics import citation_validation_metrics, review_coverage_metrics

_FEEDBACK = StructuredReviewFeedback()
_CALCULATOR = Calculator()
_RULES = BundledRulebookSource()


def _cfg(config: RunnableConfig) -> dict[str, Any]:
    return config.get("configurable") or {}


def _adapter(config: RunnableConfig):
    return _cfg(config).get("runtime_adapter")


def _summary_model(config: RunnableConfig):
    runtime = getattr(_adapter(config), "runtime", None)
    return getattr(runtime, "summary_model", None)


def _instrument(config: RunnableConfig):
    return instrumentation_from_config(config)


def _recursion_limit(state: ReviewState, config: RunnableConfig) -> int:
    stored = state.get("recursion_limit")
    if isinstance(stored, int) and stored > 0:
        return stored
    adapter = _adapter(config)
    runtime = getattr(adapter, "runtime", None)
    settings = getattr(runtime, "settings", None)
    limits = getattr(settings, "execution_limits", None)
    value = getattr(limits, "langgraph_recursion_limit", None)
    return int(value or 50)


def _metrics(state: ReviewState, config: RunnableConfig) -> ExecutionMetrics:
    instrument = _instrument(config)
    if instrument is not None:
        metrics = instrument.core_metrics()
        limit = _recursion_limit(state, config)
        return metrics.model_copy(update={"recursion_limit": limit})
    existing = state.get("execution_metrics")
    if isinstance(existing, ExecutionMetrics):
        return existing
    return ExecutionMetrics(recursion_limit=_recursion_limit(state, config))


def _persist_obs(state: ReviewState, config: RunnableConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    previous = dict(state.get("observability_context") or {})
    instrument = _instrument(config)
    if instrument is not None:
        previous = instrument.persist_context(previous)
    if extra:
        previous.update(extra)
    return previous


def _placeholder_document(pdf_path: str | None) -> Document:
    label = Path(pdf_path).name if pdf_path else "unknown.pdf"
    digest = hashlib.sha256((pdf_path or "missing").encode("utf-8")).hexdigest()
    return Document(
        document_id=digest,
        filename=label or "unknown.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text="",
                extraction_status=ExtractionStatus.UNREADABLE,
            )
        ],
        extraction_warnings=["Document ingestion failed before review."],
    )


def _failed_parse_state(
    *,
    analysis_id: str,
    pdf_path: str | None,
    error: str,
    recursion_limit: int,
) -> dict[str, Any]:
    document = _placeholder_document(pdf_path)
    state = initial_review_state(
        document,
        analysis_id=analysis_id,
        recursion_limit=recursion_limit,
    )
    state["run_status"] = AnalysisRunStatus.FAILED
    state["phase"] = AnalysisPhase.PARSE_DOCUMENT
    state["errors"] = [error]
    state["observability_context"] = {"ingestion_failed": True}
    return dict(state)


def _with_finding_currents(state: ReviewState, findings: list[Finding]) -> dict[str, Any]:
    existing = state.get("findings") or {}
    updated = dict(existing)
    for finding in findings:
        record = existing.get(finding.finding_id)
        if record is None:
            continue
        updated[finding.finding_id] = record.model_copy(update={"current": finding})
    return updated


def _preserve_human_resolution(state: ReviewState, findings: list[Finding]) -> list[Finding]:
    existing = state.get("findings") or {}
    preserved: list[Finding] = []
    for finding in findings:
        record = existing.get(finding.finding_id)
        current = finding
        if record is not None:
            prior = record.current.human_resolution
            if prior != current.human_resolution and current.human_resolution.value == "NOT_REQUIRED":
                current = current.model_copy(update={"human_resolution": prior})
        preserved.append(apply_interpretation_status(current))
    return preserved


def _rule_id_issues(state: ReviewState, findings: list[Finding]) -> list[ValidationIssue]:
    known = {rule.rule_id for rule in (state.get("review_rules") or [])}
    issues: list[ValidationIssue] = []
    for finding in findings:
        ids = [finding.rule_id, *finding.rule_ids]
        unknown = [rid for rid in ids if rid and rid not in known]
        if unknown:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "unknown_rule", finding.finding_id, ",".join(unknown)),
                    finding_id=finding.finding_id,
                    rule_id=unknown[0],
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=f"Finding {finding.finding_id} cites unknown rule identifiers: {unknown}.",
                    suggested_followup="Use only identifiers from the loaded general rulebook.",
                    requires_human_review=False,
                )
            )
        if not finding.finding_id or not finding.title or not finding.observation:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "finding_structure", finding.finding_id or "missing"),
                    finding_id=finding.finding_id or None,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation="Finding is missing a stable identifier, title, or observation.",
                    suggested_followup="Return a complete finding structure.",
                    requires_human_review=False,
                )
            )
    return issues


def calculation_results_match(recorded: str, computed: str) -> bool:
    """Treat numerically equal amounts as a match, including 12000 and 12000.00."""
    recorded_text = str(recorded).strip()
    computed_text = str(computed).strip()
    try:
        return Decimal(recorded_text) == Decimal(computed_text)
    except (InvalidOperation, ValueError):
        return recorded_text == computed_text


def _calculation_issues(findings: list[Finding]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for finding in findings:
        for index, record in enumerate(finding.calculation_records):
            try:
                computed = _CALCULATOR.compute(record.operation, dict(record.input_values))
            except (CalculatorError, KeyError, TypeError, ValueError) as exc:
                issues.append(
                    ValidationIssue(
                        issue_id=stable_id("issue", "calculation", finding.finding_id, str(index)),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=f"Calculation {record.operation!r} could not be reproduced: {exc}.",
                        suggested_followup="Recompute using the deterministic calculator and original inputs.",
                        requires_human_review=False,
                    )
                )
                continue
            if not calculation_results_match(record.result, computed.result):
                issues.append(
                    ValidationIssue(
                        issue_id=stable_id("issue", "calculation_mismatch", finding.finding_id, str(index)),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=(
                            f"Recorded calculation result {record.result!r} does not match "
                            f"the deterministic result {computed.result!r}."
                        ),
                        suggested_followup="Replace the recorded result with the calculator output.",
                        requires_human_review=False,
                    )
                )
    return issues


def _verification_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    findings = state.get("findings") or {}
    for finding_id, result in (state.get("verification_results") or {}).items():
        if finding_id not in findings:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "verification_orphan", finding_id),
                    finding_id=finding_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=f"Verification result references unknown finding {finding_id}.",
                    suggested_followup="Associate verification with an existing finding_id.",
                    requires_human_review=False,
                )
            )
            continue
        finding = findings[finding_id].current
        finding_is_ambiguous = (
            needs_human_interpretation(finding) and finding.status == FindingStatus.AMBIGUOUS
        )
        if finding_is_ambiguous:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "verification_ambiguous", finding_id),
                    finding_id=finding_id,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.AMBIGUITY,
                    explanation=result.explanation or f"Finding {finding_id} remains ambiguous.",
                    suggested_followup="Request human judgment if the ambiguity is material.",
                    requires_human_review=True,
                )
            )
        elif result.verdict in {Verdict.UNSUPPORTED, Verdict.PARTIALLY_SUPPORTED}:
            issues.append(
                ValidationIssue(
                    issue_id=stable_id("issue", "verification", finding_id, result.verdict.value),
                    finding_id=finding_id,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                    explanation=result.explanation or f"Finding {finding_id} is {result.verdict.value}.",
                    suggested_followup="Investigate additional source text or revise the finding.",
                    requires_human_review=result.verdict == Verdict.UNSUPPORTED
                    and finding.severity.value in {"HIGH", "CRITICAL"},
                )
            )
    return issues


def investigation_still_required(ctx: dict[str, Any]) -> bool:
    """Continue review only when a named finding or coverage gap still needs work."""
    if ctx.get("coverage_gaps"):
        return True
    investigation_ids = [item for item in (ctx.get("investigation_finding_ids") or []) if item]
    return bool(ctx.get("needs_additional_investigation") and investigation_ids)


def _choose_validate_route(state: ReviewState, issues: list[ValidationIssue]) -> str:
    if any(issue.issue_type in CORRECTABLE_ISSUE_TYPES and not issue.requires_human_review for issue in issues):
        return "review_agent"
    ctx = state.get("observability_context") or {}
    if investigation_still_required(ctx):
        return "review_agent"
    pending = pending_review_items(state)
    if pending or ctx.get("needs_human_judgment") or any(
        issue.requires_human_review or issue.issue_type in HUMAN_ISSUE_TYPES for issue in issues
    ):
        return "prepare_human_review"
    if ctx.get("review_complete") or not issues:
        return "generate_report"
    return "review_agent"


async def parse_document_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    pdf_path = _cfg(config).get("pdf_path")
    analysis_id = str(state.get("analysis_id") or _cfg(config).get("thread_id") or "")
    recursion_limit = _recursion_limit(state, config)
    span_cm = instrument.document_ingestion() if instrument is not None else _null_cm()
    with span_cm:
        if state.get("document") is not None and not (state.get("observability_context") or {}).get(
            "ingestion_failed"
        ):
            return {
                "phase": AnalysisPhase.PARSE_DOCUMENT,
                "execution_metrics": _metrics(state, config),
                "observability_context": _persist_obs(state, config),
                "recursion_limit": recursion_limit,
            }
        if not pdf_path:
            return _failed_parse_state(
                analysis_id=analysis_id or new_analysis_id("0" * 64),
                pdf_path=None,
                error="ingestion failed: missing pdf_path",
                recursion_limit=recursion_limit,
            )
        try:
            parsed = parse_pdf_result(pdf_path)
        except (FileNotFoundError, PdfParseError, ExtractionError, OSError) as exc:
            return _failed_parse_state(
                analysis_id=analysis_id or new_analysis_id(hashlib.sha256(str(pdf_path).encode()).hexdigest()),
                pdf_path=str(pdf_path),
                error=f"ingestion failed: {exc.__class__.__name__}",
                recursion_limit=recursion_limit,
            )
        document = parsed.document
        aid = analysis_id or new_analysis_id(document.document_id)
        seeded = initial_review_state(
            document,
            analysis_id=aid,
            company_policies=state.get("company_policies"),
            recursion_limit=recursion_limit,
        )
        adapter = _adapter(config)
        runtime = getattr(adapter, "runtime", None)
        if runtime is not None:
            runtime.document_id = document.document_id
        metadata = dict(parsed.metadata or pdf_metadata_for(document.document_id))
        _cfg(config)["document_metadata"] = metadata
        return {
            **seeded,
            "phase": AnalysisPhase.PARSE_DOCUMENT,
            "run_status": AnalysisRunStatus.IN_PROGRESS,
            "observability_context": _persist_obs(
                seeded,  # type: ignore[arg-type]
                config,
                extra={"document_page_count": document.page_count, "ingestion_failed": False},
            ),
            "execution_metrics": _metrics(seeded, config),  # type: ignore[arg-type]
        }


async def initialize_review_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    adapter = _adapter(config)
    runtime = getattr(adapter, "runtime", None)
    model_name = (
        getattr(getattr(runtime, "settings", None), "contract_analysis_model", None)
        or _cfg(config).get("model_name")
        or "gpt-5.4-mini"
    )
    recursion_limit = _recursion_limit(state, config)
    document = state.get("document")
    if document is None:
        return {
            "run_status": AnalysisRunStatus.FAILED,
            "errors": ["ingestion failed: document missing before initialize_review"],
            "phase": AnalysisPhase.INITIALIZE_REVIEW,
        }

    span_cm = instrument.node(operation="initialize_review") if instrument is not None else _null_cm()
    with span_cm:
        if instrument is not None:
            with instrument.rulebook_loading():
                rules = _RULES.load_general_rules()
                book = load_operational_rulebook()
        else:
            rules = _RULES.load_general_rules()
            book = load_operational_rulebook()

        policies = state.get("company_policies")
        policy_path = _cfg(config).get("company_policy_path")
        if policy_path and not policies:
            if instrument is not None:
                with instrument.company_policy_loading():
                    policies = _RULES.load_company_policies(policy_path)
            else:
                policies = _RULES.load_company_policies(policy_path)

        working: ReviewState = dict(state)  # type: ignore[assignment]
        working["review_rules"] = rules
        working["company_policies"] = policies
        working["rulebook_version"] = book.rulebook_version or "general-31"
        working["architecture_version"] = ARCHITECTURE_VERSION
        working["analysis_id"] = str(state.get("analysis_id") or _cfg(config).get("thread_id"))
        working["recursion_limit"] = recursion_limit

        try:
            require_full_context(document, model=str(model_name))
        except UnsupportedContractError as exc:
            return {
                "review_rules": rules,
                "company_policies": policies,
                "rulebook_version": working["rulebook_version"],
                "run_status": AnalysisRunStatus.FAILED,
                "phase": AnalysisPhase.INITIALIZE_REVIEW,
                "errors": [f"unsupported input: {exc}"],
                "observability_context": _persist_obs(
                    working, config, extra={"unsupported_input": True}
                ),
                "execution_metrics": _metrics(working, config),
                "recursion_limit": recursion_limit,
                "validation_issues": [
                    ValidationIssue(
                        issue_id=stable_id("issue", "unsupported_input", working["analysis_id"]),
                        issue_type=IssueType.UNSUPPORTED_INPUT,
                        explanation=str(exc),
                        suggested_followup="Supply a contract that fits the configured model context.",
                        requires_human_review=False,
                    )
                ],
            }

        metadata = _cfg(config).get("document_metadata") or pdf_metadata_for(document.document_id)
        messages = list(state.get("messages") or [])
        if not messages:
            messages = seed_review_messages(working, document_metadata=metadata)
        if instrument is not None and instrument.correlation is None:
            instrument.start_correlation(
                analysis_id=working["analysis_id"],
                thread_id=str(_cfg(config).get("thread_id") or working["analysis_id"]),
                document_hash=document.document_id,
                model=str(model_name),
                rulebook_version=working["rulebook_version"],
                policies=policies,
                recursion_limit=recursion_limit,
            )
        return {
            "analysis_id": working["analysis_id"],
            "architecture_version": ARCHITECTURE_VERSION,
            "review_rules": rules,
            "company_policies": policies,
            "rulebook_version": working["rulebook_version"],
            "messages": messages,
            "phase": AnalysisPhase.INITIALIZE_REVIEW,
            "run_status": AnalysisRunStatus.IN_PROGRESS,
            "recursion_limit": recursion_limit,
            "execution_metrics": _metrics(working, config),
            "observability_context": _persist_obs(working, config),
        }


async def review_agent_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    adapter = _adapter(config)
    metrics_before = state.get("execution_metrics")
    iteration = 1
    if isinstance(metrics_before, ExecutionMetrics):
        iteration = metrics_before.review_iterations + 1
    if instrument is not None:
        iteration = instrument.collector.snapshot.review_agent_iterations + 1

    span_cm = instrument.review_agent(iteration) if instrument is not None else _null_cm()
    with span_cm:
        agent = getattr(adapter, "review_agent", None)
        if agent is None:
            from contract_analysis.agents.reviewer import ReviewAgent

            runtime = getattr(adapter, "runtime", None)
            model = getattr(runtime, "review_model", None) or _cfg(config).get("review_model")
            model_name = getattr(getattr(runtime, "settings", None), "contract_analysis_model", "gpt-5.4-mini")
            agent = ReviewAgent(model, model_name=model_name, instrumentation=instrument)
        metadata = _cfg(config).get("document_metadata")
        result = await agent.invoke(state, document_metadata=metadata, iteration=iteration)

        updates: dict[str, Any] = {
            "messages": result.messages,
            "phase": AnalysisPhase.REVIEW_AGENT,
            "pending_tool_calls": list(result.pending_tool_calls or result.tool_calls),
            "execution_metrics": result.execution_metrics or _metrics(state, config),
            "observability_context": _persist_obs(
                state,
                config,
                extra={
                    "last_review_kind": result.kind.value,
                    "needs_additional_investigation": result.needs_additional_investigation,
                    "needs_human_judgment": result.needs_human_judgment,
                    "review_complete": result.review_complete,
                    "coverage_gaps": list(result.coverage_gaps),
                    "human_review_questions": list(result.human_review_questions),
                    "investigation_finding_ids": list(result.investigation_finding_ids),
                    "human_review_finding_ids": list(result.human_review_finding_ids),
                    **(
                        {"previous_response_id": result.provider_response_id}
                        if result.provider_response_id
                        else {}
                    ),
                },
            ),
        }
        if result.kind == ReviewTurnKind.MODEL_ERROR:
            updates["run_status"] = AnalysisRunStatus.FAILED
            updates["errors"] = [f"unrecoverable provider failure: {result.model_error}"]
            updates["validation_feedback"] = result.validation_feedback
            if result.execution_metrics is not None:
                updates["execution_metrics"] = result.execution_metrics.model_copy(
                    update={"provider_error": result.model_error}
                )
            return updates
        if result.kind == ReviewTurnKind.PARSE_ERROR:
            repair_state, exhausted = register_repair_attempt(
                state.get("observability_context") if isinstance(state.get("observability_context"), dict) else {},
                kind="parse_error",
                error_text=result.parse_error or result.validation_feedback,
            )
            updates["observability_context"] = _persist_obs(
                state,
                config,
                extra={
                    "last_review_kind": result.kind.value,
                    "needs_additional_investigation": result.needs_additional_investigation,
                    "needs_human_judgment": result.needs_human_judgment,
                    "review_complete": result.review_complete,
                    "coverage_gaps": list(result.coverage_gaps),
                    "human_review_questions": list(result.human_review_questions),
                    "investigation_finding_ids": list(result.investigation_finding_ids),
                    "human_review_finding_ids": list(result.human_review_finding_ids),
                    **repair_state,
                    **(
                        {"previous_response_id": result.provider_response_id}
                        if result.provider_response_id
                        else {}
                    ),
                },
            )
            updates["validation_feedback"] = result.validation_feedback
            updates["pending_tool_calls"] = []
            if exhausted:
                updates["run_status"] = AnalysisRunStatus.INCOMPLETE
                updates["errors"] = [REPAIR_STOP_MESSAGE]
            else:
                updates["run_status"] = AnalysisRunStatus.IN_PROGRESS
            return updates
        if result.kind == ReviewTurnKind.TOOL_CALLS:
            updates["validation_feedback"] = ""
            updates["run_status"] = AnalysisRunStatus.IN_PROGRESS
            return updates

        findings = _preserve_human_resolution(state, list(result.findings))
        updates["findings"] = findings
        if result.classification is not None:
            updates["classification"] = result.classification
        if result.rule_applicability:
            updates["rule_applicability"] = {item.rule_id: item for item in result.rule_applicability}
        if result.rule_outcomes:
            updates["rule_outcomes"] = {item.rule_id: item for item in result.rule_outcomes}
        verification_update: dict[str, Any] = {}
        if result.verification_results:
            verification_update.update(
                {item.finding_id: item for item in result.verification_results}
            )
        existing_findings = state.get("findings") or {}
        returned_ids = {item.finding_id for item in (result.verification_results or [])}
        for finding in findings:
            prior = existing_findings.get(finding.finding_id)
            if prior is None:
                continue
            if finding.finding_id in returned_ids:
                continue
            if finding_materially_changed(prior.current, finding):
                verification_update[finding.finding_id] = None
        if verification_update:
            updates["verification_results"] = verification_update
        updates["validation_feedback"] = ""
        updates["pending_tool_calls"] = []
        updates["run_status"] = AnalysisRunStatus.IN_PROGRESS
        return updates


async def execute_tools_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    adapter = _adapter(config)
    executor = getattr(adapter, "tool_executor", None)
    if executor is None:
        from contract_analysis.tools.executor import ReviewToolExecutor

        executor = ReviewToolExecutor(instrumentation=instrument)
    pending = list(state.get("pending_tool_calls") or [])
    existing = dict(state.get("tool_results") or {})
    span_cm = (
        instrument.node(operation="execute_tools") if instrument is not None else _null_cm()
    )
    with span_cm:
        results = dict(existing)
        for call in pending:
            if call.tool_call_id in results:
                continue
            result = await executor.execute(call, state)
            results[result.tool_call_id] = result
        return {
            "tool_results": results,
            "pending_tool_calls": [],
            "phase": AnalysisPhase.EXECUTE_TOOLS,
            "execution_metrics": _metrics(state, config),
            "observability_context": _persist_obs(state, config),
        }


async def validate_review_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    span_cm = instrument.node(operation="validate_review") if instrument is not None else _null_cm()
    with span_cm:
        derived_findings = [
            apply_interpretation_status(record.current)
            for record in (state.get("findings") or {}).values()
        ]
        working_state: ReviewState = dict(state)  # type: ignore[assignment]
        working_state["findings"] = _with_finding_currents(state, derived_findings)
        cited_findings = persist_exact_citation_matches(working_state)
        working_state["findings"] = _with_finding_currents(working_state, cited_findings)

        citation_issues: list[ValidationIssue] = []
        coverage_issues: list[ValidationIssue] = []
        if instrument is not None:
            with instrument.citation_validation() as span:
                citation_issues = validate_review_citations(working_state)
                instrument.record_citation_validation(
                    span, citation_validation_metrics({**working_state, "validation_issues": {
                        issue.issue_id: issue for issue in citation_issues
                    }})
                )
            with instrument.rule_coverage_validation() as span:
                coverage_issues = validate_rule_coverage(working_state)
                instrument.record_rule_coverage(span, review_coverage_metrics(working_state))
        else:
            citation_issues = validate_review_citations(working_state)
            coverage_issues = validate_rule_coverage(working_state)

        findings = [record.current for record in (working_state.get("findings") or {}).values()]
        extra = [
            *_rule_id_issues(working_state, findings),
            *_calculation_issues(findings),
            *_verification_issues(working_state),
            *validate_review_consistency(working_state),
        ]
        merged: dict[str, ValidationIssue] = {}
        for issue in [*citation_issues, *coverage_issues, *extra]:
            merged[issue.issue_id] = issue
        current_ids = set(merged)
        for issue_id, prior in (state.get("validation_issues") or {}).items():
            if issue_id in current_ids:
                continue
            merged[issue_id] = prior.model_copy(
                update={
                    "issue_type": IssueType.INCOMPLETE_ANALYSIS,
                    "requires_human_review": False,
                    "explanation": (
                        prior.explanation
                        if str(prior.explanation).startswith("Resolved:")
                        else f"Resolved: {prior.explanation}"
                    ),
                    "suggested_followup": "",
                }
            )
        issues = sorted(
            (item for item in merged.values() if item.issue_id in current_ids),
            key=lambda item: item.issue_id,
        )
        working: ReviewState = dict(working_state)  # type: ignore[assignment]
        working["validation_issues"] = {issue.issue_id: issue for issue in issues}
        route = _choose_validate_route(working, issues)
        feedback = _FEEDBACK.feedback_for_issues(issues) if route == "review_agent" else ""
        run_status = AnalysisRunStatus.IN_PROGRESS
        repair_state = clear_repair_state()
        stop_errors: list[str] = []
        if route == "review_agent":
            ctx = working.get("observability_context") if isinstance(working.get("observability_context"), dict) else {}
            repair_state, exhausted = register_repair_attempt(
                ctx,
                kind="validation",
                error_text=validation_repair_text(
                    [issue.issue_id for issue in issues],
                    coverage_gaps=list(ctx.get("coverage_gaps") or []),
                    investigation_finding_ids=list(ctx.get("investigation_finding_ids") or []),
                ),
            )
            if exhausted:
                route = "generate_report"
                feedback = ""
                run_status = AnalysisRunStatus.INCOMPLETE
                stop_errors = [REPAIR_STOP_MESSAGE]
        if route == "prepare_human_review":
            run_status = AnalysisRunStatus.AWAITING_HUMAN
        elif route == "generate_report" and run_status != AnalysisRunStatus.INCOMPLETE:
            run_status = AnalysisRunStatus.COMPLETE
        metrics = _metrics(state, config)
        if instrument is not None:
            metrics = instrument.core_metrics().model_copy(
                update={"recursion_limit": _recursion_limit(state, config)}
            )
        else:
            metrics = metrics.model_copy(update={"validation_passes": metrics.validation_passes + 1})
        _ = compute_coverage_metrics(working)
        updates = {
            "findings": findings,
            "validation_issues": merged,
            "validation_feedback": feedback,
            "phase": AnalysisPhase.VALIDATE_REVIEW,
            "run_status": run_status,
            "execution_metrics": metrics,
            "observability_context": _persist_obs(
                working,
                config,
                extra={
                    "validate_route": route,
                    "affected_finding_ids": sorted(
                        {issue.finding_id for issue in issues if issue.finding_id}
                    ),
                    **repair_state,
                },
            ),
        }
        if stop_errors:
            updates["errors"] = stop_errors
        return updates


async def prepare_human_review_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    span_cm = instrument.human_review_preparation() if instrument is not None else _null_cm()
    with span_cm:
        items = prepare_review_items(state)
        merged = {item.review_id: item for item in items}
        pending = pending_review_items({**state, "human_review_items": {**(state.get("human_review_items") or {}), **merged}})
        pending_finding_ids = {
            finding_id
            for item in pending
            for finding_id in item.related_finding_ids
        }
        pending_findings: list[Finding] = []
        for finding_id, record in (state.get("findings") or {}).items():
            if finding_id not in pending_finding_ids:
                continue
            if record.current.human_resolution in {
                HumanResolutionStatus.ACCEPTED,
                HumanResolutionStatus.PROVIDED,
                HumanResolutionStatus.UNRESOLVED,
            }:
                continue
            pending_findings.append(
                apply_interpretation_status(
                    record.current.model_copy(
                        update={"human_resolution": HumanResolutionStatus.PENDING}
                    )
                )
            )
        run_status = (
            AnalysisRunStatus.AWAITING_HUMAN if pending else AnalysisRunStatus.IN_PROGRESS
        )
        extra = {
            "pending_review_ids": [item.review_id for item in pending],
            "human_review_item_count": len(pending),
        }
        if instrument is not None and pending:
            extra.update(instrument.conclude_for_human_review())
        updates = {
            "human_review_items": merged,
            "phase": AnalysisPhase.PREPARE_HUMAN_REVIEW,
            "run_status": run_status,
            "execution_metrics": _metrics(state, config),
            "observability_context": _persist_obs(state, config, extra=extra),
        }
        if pending_findings:
            updates["findings"] = pending_findings
        return updates


async def human_review_interrupt_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    pending = pending_review_items(state)
    if not pending:
        return {
            "phase": AnalysisPhase.HUMAN_REVIEW_INTERRUPT,
            "run_status": AnalysisRunStatus.IN_PROGRESS,
        }
    payloads = [review_item_to_payload(item, state) for item in pending]
    instrument = _instrument(config)
    span_cm = instrument.human_review_interrupt() if instrument is not None else _null_cm()
    try:
        with span_cm:
            resume_value = interrupt(
                {
                    "review_packages": payloads,
                    "review_ids": [item.review_id for item in pending],
                    "non_interactive": not bool(_cfg(config).get("interactive", True)),
                }
            )
    except BaseException as exc:
        if is_graph_interrupt(exc):
            raise
        raise
    return {
        "phase": AnalysisPhase.HUMAN_REVIEW_INTERRUPT,
        "run_status": AnalysisRunStatus.AWAITING_HUMAN,
        "observability_context": _persist_obs(
            state, config, extra={"pending_human_resume": resume_value}
        ),
        "execution_metrics": _metrics(state, config),
    }


def _resume_decisions(resume_value: Any) -> list[Any]:
    if resume_value is None:
        return []
    if isinstance(resume_value, list):
        return resume_value
    if isinstance(resume_value, dict):
        if "decisions" in resume_value:
            raw = resume_value["decisions"]
            return list(raw) if isinstance(raw, list) else []
        if "review_id" in resume_value:
            return [resume_value]
    return []


async def record_human_decisions_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    span_cm = instrument.human_decision_recording() if instrument is not None else _null_cm()
    with span_cm:
        ctx = dict(state.get("observability_context") or {})
        resume_value = ctx.get("pending_human_resume")
        raw_decisions = _resume_decisions(resume_value)
        items = dict(state.get("human_review_items") or {})
        existing = dict(state.get("human_decisions") or {})
        pending = pending_review_items(state)
        pending_ids = {item.review_id for item in pending}

        if not raw_decisions:
            return {
                "phase": AnalysisPhase.RECORD_HUMAN_DECISIONS,
                "run_status": AnalysisRunStatus.AWAITING_HUMAN,
                "validation_feedback": "Human review resume did not include decisions.",
                "observability_context": _persist_obs(
                    state,
                    config,
                    extra={
                        "invalid_human_decision": True,
                        "human_route": "human_review_interrupt",
                        "pending_human_resume": None,
                    },
                ),
            }

        to_apply: list[Any] = []
        invalid: list[ValidationIssue] = []
        for entry in raw_decisions:
            review_id = (
                entry.review_id
                if hasattr(entry, "review_id")
                else str((entry or {}).get("review_id") or "")
            )
            if review_id in existing:
                continue
            item = items.get(review_id)
            if item is None:
                item = next((candidate for candidate in pending if candidate.review_id == review_id), None)
            if item is None:
                invalid.append(
                    ValidationIssue(
                        issue_id=stable_id("issue", "human_decision", review_id or "missing"),
                        issue_type=IssueType.INCOMPLETE_ANALYSIS,
                        explanation=f"No review item matches decision {review_id!r}.",
                        suggested_followup="Resubmit a decision for a pending review_id.",
                        requires_human_review=True,
                    )
                )
                continue
            to_apply.append(entry)

        if invalid and not to_apply:
            return {
                "phase": AnalysisPhase.RECORD_HUMAN_DECISIONS,
                "run_status": AnalysisRunStatus.AWAITING_HUMAN,
                "validation_issues": {issue.issue_id: issue for issue in invalid},
                "validation_feedback": _FEEDBACK.feedback_for_issues(invalid),
                "observability_context": _persist_obs(
                    state,
                    config,
                    extra={
                        "invalid_human_decision": True,
                        "human_route": "human_review_interrupt",
                        "pending_human_resume": None,
                    },
                ),
            }

        try:
            applied = apply_human_decisions(state, to_apply) if to_apply else {
                "human_decisions": existing,
                "findings": state.get("findings") or {},
                "applied": [],
            }
        except HumanDecisionValidationError as exc:
            issue = ValidationIssue(
                issue_id=stable_id("issue", "human_decision_invalid", str(exc)[:80]),
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation=str(exc),
                suggested_followup="Correct the human decision payload and resume again.",
                requires_human_review=True,
            )
            return {
                "phase": AnalysisPhase.RECORD_HUMAN_DECISIONS,
                "run_status": AnalysisRunStatus.AWAITING_HUMAN,
                "validation_issues": {issue.issue_id: issue},
                "validation_feedback": _FEEDBACK.feedback_for_issues([issue]),
                "errors": [f"invalid human decision: {exc}"],
                "observability_context": _persist_obs(
                    state,
                    config,
                    extra={
                        "invalid_human_decision": True,
                        "human_route": "human_review_interrupt",
                        "pending_human_resume": None,
                    },
                ),
            }

        applied_decisions = list(applied.get("applied") or [])
        requires_reassessment = any(
            decision.decision_type
            in {DecisionType.ACCEPT_INTERPRETATION, DecisionType.PROVIDE_INTERPRETATION}
            for decision in applied_decisions
        )
        working: ReviewState = dict(state)  # type: ignore[assignment]
        working["human_decisions"] = applied["human_decisions"]
        working["findings"] = applied["findings"]
        still_pending = pending_review_items(working)
        if requires_reassessment:
            human_route = "review_agent"
            run_status = AnalysisRunStatus.IN_PROGRESS
        elif still_pending:
            human_route = "prepare_human_review"
            run_status = AnalysisRunStatus.AWAITING_HUMAN
        else:
            human_route = "generate_report"
            run_status = AnalysisRunStatus.IN_PROGRESS
        if instrument is not None:
            instrument.record_human_wait_from_context(ctx)
        return {
            "human_decisions": applied["human_decisions"],
            "findings": applied["findings"],
            "phase": AnalysisPhase.RECORD_HUMAN_DECISIONS,
            "run_status": run_status,
            "validation_feedback": "",
            "execution_metrics": _metrics(working, config),
            "observability_context": _persist_obs(
                working,
                config,
                extra={
                    "invalid_human_decision": False,
                    "human_requires_reassessment": requires_reassessment,
                    "human_route": human_route,
                    "pending_human_resume": None,
                    "pending_review_ids": [item.review_id for item in still_pending],
                },
            ),
        }


def _failed_report(state: ReviewState, config: RunnableConfig) -> ContractReport:
    document = state.get("document") or _placeholder_document(_cfg(config).get("pdf_path"))
    classification = state.get("classification") or ContractClassification(
        primary_type=ContractType.UNKNOWN,
        confidence=Confidence.LOW,
        explanation="Review did not complete.",
        evidence=[],
    )
    metrics = _metrics(state, config)
    errors = state.get("errors") or []
    summary = errors[0] if errors else "Analysis failed before a complete review."
    return ContractReport(
        analysis_id=str(state.get("analysis_id") or ""),
        document_id=document.document_id,
        filename=document.filename,
        classification=classification,
        executive_summary=summary,
        extraction_warnings=list(document.extraction_warnings),
        execution_metrics=metrics,
        overall_analysis_status=OverallStatus.FAILED,
    )


async def generate_report_node(state: ReviewState, config: RunnableConfig) -> dict[str, Any]:
    instrument = _instrument(config)
    span_cm = instrument.report_generation() if instrument is not None else _null_cm()
    with span_cm:
        if instrument is not None:
            with instrument.risk_aggregation():
                aggregate_risks(state)
        else:
            aggregate_risks(state)
        working: ReviewState = dict(state)  # type: ignore[assignment]
        if working.get("run_status") not in {
            AnalysisRunStatus.FAILED,
            AnalysisRunStatus.INCOMPLETE,
        }:
            if pending_review_items(working):
                working["run_status"] = AnalysisRunStatus.AWAITING_HUMAN
            elif working.get("run_status") != AnalysisRunStatus.FAILED:
                working["run_status"] = working.get("run_status") or AnalysisRunStatus.COMPLETE
        try:
            if working.get("document") is None:
                report = _failed_report(working, config)
            else:
                report = build_report(working)
                if working.get("run_status") == AnalysisRunStatus.FAILED:
                    report = report.model_copy(
                        update={"overall_analysis_status": OverallStatus.FAILED}
                    )
                elif working.get("run_status") == AnalysisRunStatus.INCOMPLETE:
                    report = report.model_copy(
                        update={"overall_analysis_status": OverallStatus.PARTIAL}
                    )
                report = await rewrite_executive_summary(
                    report, working, _summary_model(config)
                )
        except Exception:
            report = _failed_report(working, config)
        final_status = working.get("run_status") or AnalysisRunStatus.COMPLETE
        if report.overall_analysis_status == OverallStatus.FAILED:
            final_status = AnalysisRunStatus.FAILED
        elif report.overall_analysis_status == OverallStatus.PARTIAL:
            final_status = (
                AnalysisRunStatus.INCOMPLETE
                if working.get("run_status") == AnalysisRunStatus.INCOMPLETE
                else AnalysisRunStatus.COMPLETE
            )
        elif final_status == AnalysisRunStatus.IN_PROGRESS:
            final_status = AnalysisRunStatus.COMPLETE
        metrics = _metrics(working, config)
        obs = _persist_obs(working, config)
        if instrument is not None:
            obs = instrument.finish(
                status=str(getattr(final_status, "value", final_status)).lower(),
                final=True,
            )
            metrics = instrument.core_metrics().model_copy(
                update={"recursion_limit": _recursion_limit(working, config)}
            )
        return {
            "final_report": report,
            "phase": AnalysisPhase.GENERATE_REPORT,
            "run_status": final_status
            if final_status != AnalysisRunStatus.AWAITING_HUMAN
            else AnalysisRunStatus.COMPLETE,
            "execution_metrics": metrics,
            "observability_context": obs,
            "recursion_limit": _recursion_limit(working, config),
        }


class _null_cm:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None
