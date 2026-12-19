"""Terminal interface for architecture-v2 contract review."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from contract_analysis.core.config import ConfigurationError, Settings
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    AnalysisRunStatus,
    ContractReport,
    HumanReviewItem,
    OverallStatus,
)
from contract_analysis.evaluation.runner import run_evaluation
from contract_analysis.core.state import new_analysis_id
from contract_analysis.graph import (
    get_analysis_metrics,
    get_analysis_report,
    get_analysis_status,
    get_pending_human_review_items,
    is_review_interrupted,
    resume_analysis,
    start_analysis,
)
from contract_analysis.human_review import (
    HumanDecisionValidationError,
    format_review_item_terminal,
    package_from_review_item,
    review_item_to_payload,
    validate_human_decision,
)
from contract_analysis.observability import (
    AnalysisTracer,
    ObservabilitySettings,
    create_tracer,
    tracing_notices,
)
from contract_analysis.reporting import (
    build_report_view,
    format_report_json,
    format_report_terminal,
    write_report_to_path,
)
from contract_analysis.rules import PolicyLoadError, load_company_policies_as_core
from contract_analysis.runtime.checkpoints import (
    CheckpointInspection,
    inspect_review_checkpoint,
)

_EXISTING_ANALYSIS = (
    "Analysis identifier {analysis_id!r} already exists. "
    "The CLI will not recreate or overwrite an existing analysis. "
    "Use resume, status, or metrics with this identifier, or choose a new --analysis-id."
)


def _startup_notice(settings: Settings) -> None:
    print(
        "Contract analysis uses the configured OpenAI model. "
        "The full extracted contract text is sent to the configured LLM provider "
        "for review; this is not a fully local analysis.",
        file=sys.stderr,
    )
    print(f"Model={settings.contract_analysis_model}", file=sys.stderr)


def _build_tracer() -> AnalysisTracer:
    tracer = create_tracer(ObservabilitySettings.from_env())
    for notice in tracing_notices(tracer):
        print(notice, file=sys.stderr)
    return tracer


def _trace_location_notice(tracer: AnalysisTracer) -> None:
    root = tracer.root
    if tracer.enabled and root is not None and root.exported:
        print(
            f"LangSmith trace: project={tracer.settings.project} trace_id={root.trace_id}",
            file=sys.stderr,
        )
    if tracer.stats.snapshot().get("export_errors"):
        print(
            "LangSmith export reported errors; analysis results are unaffected "
            "(see observability_degraded events in the local trace log).",
            file=sys.stderr,
        )


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def _run_status(state: dict[str, Any] | None) -> str | None:
    if not state:
        return None
    return _enum_value(state.get("run_status"))


def _json_dump(payload: Any) -> str:
    return json.dumps(payload, indent=2, default=str)


def _review_payloads(items: list[HumanReviewItem], state: dict[str, Any]) -> list[dict[str, Any]]:
    return [review_item_to_payload(item, state) for item in items]


def _print_extraction_warnings(state: dict[str, Any]) -> None:
    document = state.get("document")
    warnings = list(getattr(document, "extraction_warnings", None) or [])
    details = list(getattr(document, "extraction_warning_details", None) or [])
    if not warnings and not details:
        return
    print("Extraction warnings:", file=sys.stderr)
    for warning in warnings:
        print(f"  - {warning}", file=sys.stderr)
    for detail in details:
        page = getattr(detail, "page_number", None)
        message = getattr(detail, "message", None) or str(detail)
        prefix = f"page {page}: " if page is not None else ""
        line = f"  - {prefix}{message}"
        if line not in {f"  - {w}" for w in warnings}:
            print(line, file=sys.stderr)


def _print_execution_status(analysis_id: str, state: dict[str, Any]) -> None:
    status = _run_status(state) or "UNKNOWN"
    print(f"Analysis ID: {analysis_id}", file=sys.stderr)
    print(f"Run status: {status}", file=sys.stderr)
    errors = state.get("errors") or []
    for error in errors:
        print(f"Error: {error}", file=sys.stderr)


def _display_review_item(item: HumanReviewItem, state: dict[str, Any]) -> None:
    print(format_review_item_terminal(item, state), file=sys.stderr)
    package = package_from_review_item(item)
    if item.related_rule_ids:
        print(f"Associated rules: {', '.join(item.related_rule_ids)}", file=sys.stderr)
    if item.related_sections:
        print(f"Relevant sections: {', '.join(item.related_sections)}", file=sys.stderr)
    pages = package.page_numbers or sorted({ev.page_number for ev in item.evidence})
    if pages:
        print("Original pages: " + ", ".join(str(page) for page in pages), file=sys.stderr)
    findings = state.get("findings") or {}
    conflicting: list[str] = []
    for finding_id in item.related_finding_ids:
        record = findings.get(finding_id)
        finding = getattr(record, "current", None)
        if finding is None:
            continue
        for evidence in getattr(finding, "conflicting_evidence", None) or []:
            conflicting.append(
                f'p.{evidence.page_number} "{evidence.exact_quote}"'
            )
    if conflicting:
        print("Conflicting provisions:", file=sys.stderr)
        for line in conflicting:
            print(f"  - {line}", file=sys.stderr)
    if item.implications:
        print(f"Practical consequences: {item.implications}", file=sys.stderr)
    question = package.question or item.recommended_action
    if question:
        print(f"Clarification question: {question}", file=sys.stderr)


def _prompt(label: str) -> str:
    return input(label).strip()


def _collect_one_decision(item: HumanReviewItem, state: dict[str, Any]) -> dict[str, Any]:
    while True:
        _display_review_item(item, state)
        print("Options:", file=sys.stderr)
        missing_information = item.issue_type.value == "MISSING_INFORMATION"
        if not missing_information:
            print("  1. ACCEPT_INTERPRETATION", file=sys.stderr)
        print("  2. PROVIDE_MISSING_INFORMATION" if missing_information else "  2. PROVIDE_INTERPRETATION", file=sys.stderr)
        print("  3. LEAVE_UNRESOLVED", file=sys.stderr)
        choice = ""
        allowed = {"2", "3"} if missing_information else {"1", "2", "3"}
        while choice not in allowed:
            choice = _prompt("Select option (2/3): " if missing_information else "Select option (1/2/3): ")
            if choice not in allowed:
                print(
                    "Choose a listed option. A decision is not recorded until you choose.",
                    file=sys.stderr,
                )
        reviewer = ""
        while not reviewer:
            reviewer = _prompt("Reviewer identifier: ")
            if not reviewer:
                print("Reviewer identifier is required.", file=sys.stderr)
        justification = _prompt("Justification: ")
        selected: str | None = None
        decision_type = "LEAVE_UNRESOLVED"
        if choice == "1":
            decision_type = "ACCEPT_INTERPRETATION"
            options = list(item.alternative_interpretations)
            if not options:
                print(
                    "No listed interpretations are available; provide an interpretation instead.",
                    file=sys.stderr,
                )
                decision_type = "PROVIDE_INTERPRETATION"
                selected = _prompt("Your interpretation: ")
            else:
                for idx, option in enumerate(options, start=1):
                    print(f"  {idx}. {option}", file=sys.stderr)
                while selected is None:
                    pick = _prompt("Select interpretation number: ")
                    try:
                        selected = options[int(pick) - 1]
                    except (ValueError, IndexError):
                        print("Select a listed interpretation number.", file=sys.stderr)
        elif choice == "2":
            decision_type = "PROVIDE_INTERPRETATION"
            selected = _prompt("Missing information or clarification: " if missing_information else "Your interpretation: ")
        raw = {
            "review_id": item.review_id,
            "decision_type": decision_type,
            "selected_interpretation": selected,
            "justification": justification,
            "reviewer": reviewer,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        try:
            normalized = validate_human_decision(raw, item)
        except (HumanDecisionValidationError, ValueError) as exc:
            print(f"Decision was not accepted: {exc}", file=sys.stderr)
            print("Re-enter this review item. Nothing was submitted to the graph.", file=sys.stderr)
            continue
        return normalized.model_dump(mode="json")


def _collect_human_decisions(
    items: list[HumanReviewItem],
    state: dict[str, Any],
) -> list[dict[str, Any]]:
    return [_collect_one_decision(item, state) for item in items]


async def _inspect(analysis_id: str, settings: Settings) -> CheckpointInspection:
    return await inspect_review_checkpoint(analysis_id, settings=settings)


async def _locate_analysis(
    analysis_id: str,
    settings: Settings,
) -> tuple[dict[str, Any] | None, str | None]:
    inspection = await inspect_review_checkpoint(analysis_id, settings=settings)
    if inspection.health in {"corrupted", "incompatible"}:
        return None, inspection.error or "checkpoint could not be read"
    if inspection.found:
        return inspection.state, None
    state = await get_analysis_status(analysis_id, settings=settings)
    if state is not None:
        return state, None
    return None, None


def _pending_payload(
    analysis_id: str,
    state: dict[str, Any],
    items: list[HumanReviewItem],
) -> dict[str, Any]:
    document = state.get("document")
    return {
        "analysis_id": analysis_id,
        "run_status": AnalysisRunStatus.AWAITING_HUMAN.value,
        "pending_human_review": True,
        "complete": False,
        "document_id": getattr(document, "document_id", None),
        "filename": getattr(document, "filename", None),
        "review_items": _review_payloads(items, state),
        "errors": list(state.get("errors") or []),
    }


def _emit_pending(
    *,
    analysis_id: str,
    state: dict[str, Any],
    items: list[HumanReviewItem],
    as_json: bool,
) -> None:
    payload = _pending_payload(analysis_id, state, items)
    print(
        f"Analysis paused for human review. Resume with analysis id: {analysis_id}",
        file=sys.stderr,
    )
    if as_json:
        print(_json_dump(payload))
        return
    print("Pending human review")
    print(f"Analysis ID: {analysis_id}")
    print(f"Pending review items: {len(items)}")
    for item in items:
        print(f"- {item.review_id}: {item.title}")
        print(_json_dump(review_item_to_payload(item, state)))


def _report_from_state(state: dict[str, Any]) -> ContractReport | None:
    report = state.get("final_report")
    return report if isinstance(report, ContractReport) else None


def _emit_report(
    state: dict[str, Any],
    *,
    as_json: bool,
    output_path: str | None,
) -> ContractReport | None:
    report = _report_from_state(state)
    if report is None:
        return None
    view = None
    try:
        view = build_report_view(state)  # type: ignore[arg-type]
    except Exception:
        view = None
    if as_json:
        print(format_report_json(report, view=view))
    else:
        print(format_report_terminal(report, view=view))
    if output_path:
        write_report_to_path(report, output_path, as_json=as_json)
    return report


def _exit_code_for_state(state: dict[str, Any], report: ContractReport | None) -> int:
    status = _run_status(state)
    if status in {AnalysisRunStatus.FAILED.value, AnalysisRunStatus.INCOMPLETE.value}:
        return 1
    if report is not None and report.overall_analysis_status == OverallStatus.FAILED:
        return 1
    return 0


async def _awaiting_human(analysis_id: str, settings: Settings, state: dict[str, Any]) -> bool:
    status = _run_status(state)
    if status == AnalysisRunStatus.AWAITING_HUMAN.value:
        return True
    if status in {
        AnalysisRunStatus.COMPLETE.value,
        AnalysisRunStatus.FAILED.value,
        AnalysisRunStatus.INCOMPLETE.value,
    }:
        return False
    try:
        return await is_review_interrupted(analysis_id, settings=settings)
    except Exception:
        return False


async def _handle_human_review_loop(
    *,
    analysis_id: str,
    settings: Settings,
    state: dict[str, Any],
    interactive: bool,
    tracer: AnalysisTracer,
    as_json: bool,
    output_path: str | None,
) -> tuple[dict[str, Any], int]:
    current = state
    while await _awaiting_human(analysis_id, settings, current):
        items = await get_pending_human_review_items(analysis_id, settings=settings)
        if not items:
            stored = list((current.get("human_review_items") or {}).values())
            decided = set((current.get("human_decisions") or {}).keys())
            items = [item for item in stored if item.review_id not in decided]
        if not interactive:
            _emit_pending(
                analysis_id=analysis_id,
                state=current,
                items=items,
                as_json=as_json,
            )
            return current, 0
        if not items:
            print("Human review is pending but no review items were found.", file=sys.stderr)
            return current, 1
        decisions = _collect_human_decisions(items, current)
        current = await resume_analysis(
            analysis_id,
            decisions,
            settings=settings,
            interactive=True,
            tracer=tracer,
        )
        _print_execution_status(analysis_id, current)
        _print_extraction_warnings(current)
    report = _emit_report(current, as_json=as_json, output_path=output_path)
    if report is None and as_json:
        print(
            _json_dump(
                {
                    "analysis_id": analysis_id,
                    "run_status": _run_status(current),
                    "errors": list(current.get("errors") or []),
                    "complete": False,
                }
            )
        )
    return current, _exit_code_for_state(current, report)


async def _analyze(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    _startup_notice(settings)
    pdf_path = Path(args.pdf_path)
    if not pdf_path.is_file():
        print(f"Contract file not found: {pdf_path}", file=sys.stderr)
        return 2
    if pdf_path.suffix.lower() != ".pdf":
        print(f"Unsupported input: expected a PDF file, got {pdf_path.name}", file=sys.stderr)
        return 2

    policies = None
    policy_path = args.company_policy
    if policy_path:
        try:
            policies = load_company_policies_as_core(policy_path)
        except (PolicyLoadError, OSError, ValueError) as exc:
            print(f"Company policy could not be loaded: {exc}", file=sys.stderr)
            return 2

    analysis_id = args.analysis_id or new_analysis_id(
        stable_id("pending", pdf_path.name, uuid4().hex)
    )
    existing, incompatibility = await _locate_analysis(analysis_id, settings)
    if incompatibility:
        print(incompatibility, file=sys.stderr)
        return 2
    if existing is not None:
        print(_EXISTING_ANALYSIS.format(analysis_id=analysis_id), file=sys.stderr)
        return 2

    settings.ensure_runtime_dirs()
    tracer = _build_tracer()
    as_json = args.format == "json"
    interactive = not args.non_interactive
    print(f"Starting analysis {analysis_id}", file=sys.stderr)
    try:
        state = await start_analysis(
            pdf_path=str(pdf_path.resolve()),
            settings=settings,
            analysis_id=analysis_id,
            company_policies=policies,
            company_policy_path=policy_path,
            interactive=interactive,
            tracer=tracer,
            force_fresh=bool(getattr(args, "force_fresh", False)),
        )
    finally:
        tracer.flush()
        _trace_location_notice(tracer)

    _print_execution_status(analysis_id, state)
    _print_extraction_warnings(state)
    _, code = await _handle_human_review_loop(
        analysis_id=analysis_id,
        settings=settings,
        state=state,
        interactive=interactive,
        tracer=tracer,
        as_json=as_json,
        output_path=args.output,
    )
    return code


async def _resume(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    analysis_id = args.analysis_id
    inspection = await _inspect(analysis_id, settings)
    if inspection.health in {"corrupted", "incompatible"}:
        print(inspection.error or "checkpoint could not be read", file=sys.stderr)
        return 2
    state, incompatibility = await _locate_analysis(analysis_id, settings)
    if incompatibility:
        print(incompatibility, file=sys.stderr)
        return 2
    if state is None:
        print(f"No analysis found for identifier {analysis_id!r}.", file=sys.stderr)
        return 2

    as_json = args.format == "json"
    interactive = not args.non_interactive
    status = _run_status(state)
    interrupted = await _awaiting_human(analysis_id, settings, state)
    if not interrupted:
        print(f"Analysis {analysis_id} is not awaiting human review.", file=sys.stderr)
        print(f"Run status: {status or 'UNKNOWN'}", file=sys.stderr)
        report = await get_analysis_report(analysis_id, settings=settings)
        if report is not None:
            state = dict(state)
            state["final_report"] = report
            _emit_report(state, as_json=as_json, output_path=getattr(args, "output", None))
        elif as_json:
            print(
                _json_dump(
                    {
                        "analysis_id": analysis_id,
                        "run_status": status,
                        "complete": status == AnalysisRunStatus.COMPLETE.value,
                        "errors": list(state.get("errors") or []),
                    }
                )
            )
        return _exit_code_for_state(state, report)

    tracer = _build_tracer()
    try:
        _, code = await _handle_human_review_loop(
            analysis_id=analysis_id,
            settings=settings,
            state=state,
            interactive=interactive,
            tracer=tracer,
            as_json=as_json,
            output_path=getattr(args, "output", None),
        )
    finally:
        tracer.flush()
        _trace_location_notice(tracer)
    return code


def _status_payload(
    analysis_id: str,
    state: dict[str, Any],
    pending: list[HumanReviewItem],
) -> dict[str, Any]:
    document = state.get("document")
    report = _report_from_state(state)
    unresolved: list[dict[str, Any]] = []
    if report is not None:
        unresolved = [
            {"finding_id": finding.finding_id, "title": finding.title}
            for finding in report.unresolved_findings
        ]
    else:
        for record in (state.get("findings") or {}).values():
            finding = record.current
            if finding.status.value in {"AMBIGUOUS", "UNVERIFIED"}:
                unresolved.append({"finding_id": finding.finding_id, "title": finding.title})
    decisions = [
        decision.model_dump(mode="json")
        for decision in (state.get("human_decisions") or {}).values()
    ]
    context = dict(state.get("observability_context") or {})
    return {
        "analysis_id": analysis_id,
        "architecture_version": state.get("architecture_version"),
        "document_id": getattr(document, "document_id", None),
        "filename": getattr(document, "filename", None),
        "run_status": _run_status(state),
        "phase": _enum_value(state.get("phase")),
        "has_report": report is not None,
        "overall_analysis_status": (
            report.overall_analysis_status.value if report is not None else None
        ),
        "completed_review": {
            "human_decisions": decisions,
            "finding_count": len(state.get("findings") or {}),
            "rule_outcome_count": len(state.get("rule_outcomes") or {}),
        },
        "pending_human_review_items": _review_payloads(pending, state),
        "unresolved_issues": unresolved,
        "errors": list(state.get("errors") or []),
        "observability_context": {
            key: context.get(key)
            for key in (
                "root_trace_id",
                "root_run_id",
                "latest_trace_id",
                "latest_run_id",
                "continuation_of_trace_id",
                "continuation_of_run_id",
                "trace_ids",
                "tracing_status",
            )
            if key in context
        }
        or context,
    }


async def _status(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    analysis_id = args.analysis_id
    inspection = await _inspect(analysis_id, settings)
    if inspection.health in {"corrupted", "incompatible"}:
        print(inspection.error or "checkpoint could not be read", file=sys.stderr)
        print(
            _json_dump(
                {
                    "analysis_id": analysis_id,
                    "health": inspection.health,
                    "error": inspection.error,
                    "checkpoint_path": inspection.checkpoint_path,
                }
            )
        )
        return 2
    state, incompatibility = await _locate_analysis(analysis_id, settings)
    if incompatibility:
        print(incompatibility, file=sys.stderr)
        return 2
    if state is None:
        print(f"No analysis found for identifier {analysis_id!r}.", file=sys.stderr)
        return 2
    pending = await get_pending_human_review_items(analysis_id, settings=settings)
    print(_json_dump(_status_payload(analysis_id, state, pending)))
    return 0


def _metrics_payload(metrics: dict[str, Any]) -> dict[str, Any]:
    execution = dict(metrics.get("execution_metrics") or {})
    tokens_unknown = bool(metrics.get("tokens_unknown"))
    return {
        "analysis_id": metrics.get("analysis_id"),
        "document_id": metrics.get("document_id"),
        "run_status": metrics.get("run_status"),
        "architecture_version": metrics.get("architecture_version"),
        "model_calls": metrics.get("llm_requests", execution.get("llm_calls")),
        "agent_iterations": metrics.get(
            "review_agent_iterations", execution.get("review_iterations")
        ),
        "graph_steps": metrics.get("langgraph_node_executions"),
        "tool_calls": metrics.get("tool_calls", execution.get("tool_calls")),
        "token_usage": {
            "input_tokens": metrics.get("input_tokens"),
            "output_tokens": metrics.get("output_tokens"),
            "total_tokens": metrics.get("total_tokens"),
            "tokens_unknown": tokens_unknown,
        },
        "processing_duration_seconds": metrics.get("active_execution_seconds"),
        "human_waiting_seconds": metrics.get("human_waiting_seconds"),
        "estimated_cost_usd": metrics.get("estimated_cost_usd"),
        "cost_unknown": metrics.get("estimated_cost_usd") is None,
        "recursion_limit": metrics.get("recursion_limit"),
        "provider_error": metrics.get("provider_error"),
        "execution_metrics": execution,
        "raw": metrics,
    }


async def _evaluate(args: argparse.Namespace, *, architecture: str) -> int:
    settings = Settings.from_env()
    _startup_notice(settings)
    pdf_path = Path(args.pdf_path)
    if not pdf_path.is_file():
        print(f"Contract file not found: {pdf_path}", file=sys.stderr)
        return 2
    if pdf_path.suffix.lower() != ".pdf":
        print(f"Unsupported input: expected a PDF file, got {pdf_path.name}", file=sys.stderr)
        return 2
    print(
        "This evaluation command performs billable model calls. "
        "It was invoked explicitly and is not part of routine tests.",
        file=sys.stderr,
    )
    try:
        result = await run_evaluation(
            pdf_path,
            settings=settings,
            company_policy=args.company_policy,
            runs=args.runs,
            expected_path=args.expected,
            architecture=architecture,
            output_path=args.output,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(_json_dump(result))
    return 0


async def _metrics(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    analysis_id = args.analysis_id
    inspection = await _inspect(analysis_id, settings)
    if inspection.health in {"corrupted", "incompatible"}:
        print(inspection.error or "checkpoint could not be read", file=sys.stderr)
        return 2
    state, incompatibility = await _locate_analysis(analysis_id, settings)
    if incompatibility:
        print(incompatibility, file=sys.stderr)
        return 2
    if state is None:
        print(f"No analysis found for identifier {analysis_id!r}.", file=sys.stderr)
        return 2
    metrics = await get_analysis_metrics(analysis_id, settings=settings)
    print(_json_dump(_metrics_payload(metrics)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="contract_analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Review a user-supplied contract PDF")
    analyze.add_argument("pdf_path", help="Path to contract PDF")
    analyze.add_argument("--company-policy", dest="company_policy", default=None)
    analyze.add_argument("--format", choices=("text", "json"), default="text")
    analyze.add_argument("--non-interactive", action="store_true")
    analyze.add_argument("--analysis-id", default=None)
    analyze.add_argument("--output", default=None)
    analyze.add_argument("--force-fresh", action="store_true")

    resume = sub.add_parser("resume", help="Resume an interrupted review")
    resume.add_argument("analysis_id")
    resume.add_argument("--non-interactive", action="store_true")
    resume.add_argument("--format", choices=("text", "json"), default="text")
    resume.add_argument("--output", default=None)

    status = sub.add_parser("status", help="Inspect persisted review state")
    status.add_argument("analysis_id")

    metrics = sub.add_parser("metrics", help="Show accumulated execution metrics")
    metrics.add_argument("analysis_id")

    evaluate_baseline = sub.add_parser(
        "evaluate-baseline",
        help="User-initiated baseline evaluation of a user-supplied PDF",
    )
    evaluate_baseline.add_argument("pdf_path", help="Path to contract PDF")
    evaluate_baseline.add_argument("--company-policy", dest="company_policy", default=None)
    evaluate_baseline.add_argument("--runs", type=int, default=1)
    evaluate_baseline.add_argument("--expected", default=None)
    evaluate_baseline.add_argument("--output", default=None)

    evaluate = sub.add_parser(
        "evaluate",
        help="User-initiated evaluation of the current analysis architecture",
    )
    evaluate.add_argument("pdf_path", help="Path to contract PDF")
    evaluate.add_argument("--company-policy", dest="company_policy", default=None)
    evaluate.add_argument("--runs", type=int, default=10)
    evaluate.add_argument("--expected", default=None)
    evaluate.add_argument("--output", default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "analyze":
            return asyncio.run(_analyze(args))
        if args.command == "resume":
            return asyncio.run(_resume(args))
        if args.command == "status":
            return asyncio.run(_status(args))
        if args.command == "metrics":
            return asyncio.run(_metrics(args))
        if args.command == "evaluate-baseline":
            return asyncio.run(_evaluate(args, architecture="baseline"))
        if args.command == "evaluate":
            return asyncio.run(_evaluate(args, architecture="revised"))
    except ConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
