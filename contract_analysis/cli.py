"""Terminal interface for contract analysis."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgraph.types import Command

from contract_analysis.core.config import ConfigurationError, Settings
from contract_analysis.core.models import CompanyPolicy, OverallStatus
from contract_analysis.core.state import AnalysisState, initial_execution_budget
from contract_analysis.graph.builder import compile_analysis_graph
from contract_analysis.graph.tracing import final_status, root_metadata
from contract_analysis.human_review import format_review_item_terminal, human_review_items_from_payloads
from contract_analysis.observability import (
    CONTINUATION_RUN_NAME,
    ROOT_RUN_NAME,
    AnalysisTracer,
    ObservabilitySettings,
    create_tracer,
    tracing_notices,
)
from contract_analysis.reporting import build_report, format_report_json, format_report_terminal
from contract_analysis.rules import ValidatedCompanyPolicy, load_company_policies
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.checkpoints import CheckpointSession, clear_analysis_thread
from contract_analysis.runtime.context import Runtime


def _policy_to_company(policies: list[ValidatedCompanyPolicy]) -> list[CompanyPolicy]:
    return [
        CompanyPolicy(
            policy_id=p.policy_id,
            name=p.name,
            category=p.policy_id,
            assigned_agent=p.assigned_agent,
            requirements=p.criteria,
            applicability_guidance=p.rationale,
            severity_if_unmet=p.severity,
        )
        for p in policies
    ]


def _startup_notice(settings: Settings) -> None:
    print(
        "Contract analysis uses the configured OpenAI model and embedding APIs. "
        "Contract excerpts are sent to the external provider for inference; "
        "this is not a fully local analysis.",
        file=sys.stderr,
    )
    print(
        f"Model={settings.contract_analysis_model} "
        f"Embeddings={settings.contract_analysis_embedding_model}",
        file=sys.stderr,
    )


def _collect_human_decisions(payloads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = human_review_items_from_payloads(payloads)
    decisions: list[dict[str, Any]] = []
    for item, payload in zip(items, payloads, strict=False):
        format_review_item_terminal(item, payload)
        print("Options:", file=sys.stderr)
        print("  1. Accept a listed interpretation", file=sys.stderr)
        print("  2. Provide a different interpretation", file=sys.stderr)
        print("  3. Leave unresolved", file=sys.stderr)
        choice = input("Select option (1/2/3): ").strip()
        reviewer = input("Reviewer identifier: ").strip()
        justification = input("Justification: ").strip()
        decision_type = "LEAVE_UNRESOLVED"
        selected: str | None = None
        if choice == "1":
            decision_type = "ACCEPT_INTERPRETATION"
            options = item.alternative_interpretations
            if options:
                for idx, option in enumerate(options, start=1):
                    print(f"  {idx}. {option}")
                pick = input("Select interpretation number: ").strip()
                try:
                    selected = options[int(pick) - 1]
                except (ValueError, IndexError):
                    selected = options[0] if options else None
        elif choice == "2":
            decision_type = "PROVIDE_INTERPRETATION"
            selected = input("Your interpretation: ").strip()
        decisions.append(
            {
                "review_id": item.review_id,
                "decision_type": decision_type,
                "selected_interpretation": selected,
                "justification": justification,
                "reviewer": reviewer,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )
    return decisions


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


async def _invoke_with_interrupts(
    *,
    pdf_path: str,
    settings: Settings,
    thread_id: str,
    company_policies: list[CompanyPolicy] | None,
    interactive: bool,
    checkpointer,
    tracer: AnalysisTracer | None = None,
) -> AnalysisState:
    runtime = Runtime.from_settings(
        settings,
        analysis_id=thread_id,
        document_id="pending",
        execution_budget=initial_execution_budget(),
        thread_id=thread_id,
        tracer=tracer,
    )
    tracer = runtime.tracer
    adapter = RuntimeAdapter(runtime)
    config = {
        "configurable": {
            "thread_id": thread_id,
            "runtime_adapter": adapter,
            "pdf_path": pdf_path,
            "interactive": interactive,
        },
        "recursion_limit": settings.execution_limits.langgraph_recursion_limit,
    }
    initial: AnalysisState = {
        "analysis_id": thread_id,
        "execution_budget": initial_execution_budget(),
        "company_policies": company_policies,
    }
    compiled = compile_analysis_graph(checkpointer=checkpointer)
    with tracer.analysis_root(
        name=ROOT_RUN_NAME,
        metadata=root_metadata(
            runtime, thread_id=thread_id, run_kind="analysis", interactive=interactive
        ),
        inputs={"filename": Path(pdf_path).name},
    ):
        initial["observability_context"] = tracer.correlation_context(
            analysis_id=thread_id, thread_id=thread_id
        )
        result = await compiled.ainvoke(initial, config)

        while isinstance(result, dict) and result.get("__interrupt__"):
            interrupts = result["__interrupt__"]
            if not interactive:
                break
            payloads: list[dict[str, Any]] = []
            for entry in interrupts:
                value = entry.value if hasattr(entry, "value") else entry
                if isinstance(value, dict) and "review_packages" in value:
                    payloads.extend(value["review_packages"])
            decisions = _collect_human_decisions(payloads)
            result = await compiled.ainvoke(
                Command(resume={"decisions": decisions}),
                config,
            )
        status = final_status(result)
        tracer.finish(result, status=status, final=status != "interrupted_for_human_review")
    tracer.flush()
    return result  # type: ignore[return-value]


async def _analyze(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    _startup_notice(settings)
    pdf_path = str(Path(args.pdf_path).resolve())
    if not Path(pdf_path).is_file():
        print(f"Contract file not found: {pdf_path}", file=sys.stderr)
        return 2

    policies: list[CompanyPolicy] | None = None
    if args.company_policy:
        validated = load_company_policies(args.company_policy)
        policies = _policy_to_company(validated)

    thread_id = args.analysis_id or f"analysis_{Path(pdf_path).stem}"
    settings.ensure_runtime_dirs()
    tracer = _build_tracer()

    async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
        if args.fresh:
            await clear_analysis_thread(checkpointer, thread_id, settings)
        final_state = await _invoke_with_interrupts(
            pdf_path=pdf_path,
            settings=settings,
            thread_id=thread_id,
            company_policies=policies,
            interactive=not args.non_interactive,
            checkpointer=checkpointer,
            tracer=tracer,
        )
    _trace_location_notice(tracer)

    report = final_state.get("final_report")
    if report is None and final_state.get("document"):
        try:
            report = build_report(final_state)
        except ValueError:
            report = None

    if args.format == "json":
        if report is None:
            print(json.dumps({"analysis_id": thread_id, "errors": final_state.get("errors", [])}))
        else:
            print(format_report_json(report))
    else:
        if report is not None:
            print(format_report_terminal(report))
        for error in final_state.get("errors") or []:
            print(error, file=sys.stderr)

    if report and report.overall_analysis_status == OverallStatus.FAILED:
        return 1
    if final_state.get("awaiting_human_review"):
        print(f"Analysis paused for human review. Resume with analysis id: {thread_id}")
        return 0
    return 0


async def _resume(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    thread_id = args.analysis_id
    interactive = not args.non_interactive
    tracer = _build_tracer()
    async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
        compiled = compile_analysis_graph(checkpointer=checkpointer)
        lookup = {"configurable": {"thread_id": thread_id}}
        if await checkpointer.aget_tuple(lookup) is None:
            print("No checkpoint found for analysis id.", file=sys.stderr)
            return 2
        snapshot = await compiled.aget_state(lookup)
        values = snapshot.values or {}
        document = values.get("document")
        runtime = Runtime.from_settings(
            settings,
            analysis_id=values.get("analysis_id") or thread_id,
            document_id=document.document_id if document is not None else "pending",
            execution_budget=values.get("execution_budget"),
            thread_id=thread_id,
            tracer=tracer,
        )
        adapter = RuntimeAdapter(runtime)
        config = {
            "configurable": {
                "thread_id": thread_id,
                "runtime_adapter": adapter,
                "interactive": interactive,
            },
            "recursion_limit": settings.execution_limits.langgraph_recursion_limit,
        }
        previous = dict(values.get("observability_context") or {})
        with tracer.analysis_root(
            name=CONTINUATION_RUN_NAME,
            metadata=root_metadata(
                runtime,
                thread_id=thread_id,
                run_kind="continuation",
                interactive=interactive,
                previous_context=previous,
            ),
        ):
            if args.non_interactive:
                result = await compiled.ainvoke(Command(resume={}), config)
            else:
                payloads: list[dict[str, Any]] = []
                for pending in snapshot.interrupts:
                    value = pending.value
                    if isinstance(value, dict):
                        payloads.extend(value.get("review_packages", []))
                decisions = _collect_human_decisions(payloads)
                result = await compiled.ainvoke(Command(resume={"decisions": decisions}), config)
            status = final_status(result)
            tracer.finish(result, status=status, final=status != "interrupted_for_human_review")
        tracer.flush()
    _trace_location_notice(tracer)
    report = result.get("final_report")
    if args.format == "json" and report:
        print(format_report_json(report))
    elif report:
        print(format_report_terminal(report))
    return 0


async def _status(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
        config = {"configurable": {"thread_id": args.analysis_id}}
        if await checkpointer.aget_tuple(config) is None:
            print("not_found")
            return 2
        snapshot = await compile_analysis_graph(checkpointer=checkpointer).aget_state(config)
        values = snapshot.values or {}
        print(json.dumps({
            "analysis_id": args.analysis_id,
            "awaiting_human_review": values.get("awaiting_human_review"),
            "has_report": values.get("final_report") is not None,
            "errors": values.get("errors", []),
            "observability": values.get("observability_context") or {},
        }))
    return 0


async def _metrics(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    async with CheckpointSession(settings.contract_analysis_db_path) as checkpointer:
        config = {"configurable": {"thread_id": args.analysis_id}}
        if await checkpointer.aget_tuple(config) is None:
            return 2
        snapshot = await compile_analysis_graph(checkpointer=checkpointer).aget_state(config)
        budget = (snapshot.values or {}).get("execution_budget")
        print(json.dumps(budget.model_dump(mode="json") if budget else {}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="contract_analysis")
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Analyze a user-supplied contract PDF")
    analyze.add_argument("pdf_path", help="Path to contract PDF")
    analyze.add_argument("--company-policy", dest="company_policy", default=None)
    analyze.add_argument("--format", choices=("text", "json"), default="text")
    analyze.add_argument("--non-interactive", action="store_true")
    analyze.add_argument("--analysis-id", default=None)
    analyze.add_argument(
        "--fresh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Clear any existing checkpoint for this analysis id before running (default: true)",
    )
    analyze.add_argument("--output", default=None)

    resume = sub.add_parser("resume", help="Resume interrupted analysis")
    resume.add_argument("analysis_id")
    resume.add_argument("--non-interactive", action="store_true")
    resume.add_argument("--format", choices=("text", "json"), default="text")

    status = sub.add_parser("status", help="Inspect analysis checkpoint")
    status.add_argument("analysis_id")

    metrics = sub.add_parser("metrics", help="Show execution metrics")
    metrics.add_argument("analysis_id")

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
    except ConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())