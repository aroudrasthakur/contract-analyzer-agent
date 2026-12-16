"""Terminal and JSON report output helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from contract_analysis.core.models import ContractReport


def format_report_terminal(report: ContractReport) -> str:
    lines = [
        "=" * 72,
        "CONTRACT ANALYSIS REPORT",
        "=" * 72,
        f"File: {report.filename}",
        f"Document ID: {report.document_id}",
        f"Analysis ID: {report.analysis_id}",
        f"Status: {report.overall_analysis_status.value}",
        "",
        "Executive summary",
        "-" * 40,
        report.executive_summary,
        "",
        _section("Financial analysis", report.financial_findings),
        _section("Obligations analysis", report.obligations_findings),
        _section("Legal and commercial risks", report.legal_risk_findings),
        _section("Lifecycle analysis", report.lifecycle_findings),
        _section("Completeness and consistency", report.completeness_findings),
        "",
        "Rule coverage",
        "-" * 40,
    ]
    for entry in report.rule_coverage:
        lines.append(
            f"  {entry.rule_id}: evaluated={entry.evaluated} "
            f"findings={','.join(entry.finding_ids) or '-'} "
            f"({entry.status_summary})"
        )
    if report.human_decisions:
        lines.extend(["", "Human review decisions", "-" * 40])
        for decision in report.human_decisions:
            lines.append(
                f"  {decision.review_id}: {decision.decision_type.value} "
                f"by {decision.reviewer} — {decision.justification}"
            )
    lines.extend(
        [
            "",
            "Execution metrics",
            "-" * 40,
            (
                f"LLM calls: {report.execution_metrics.llm_calls}, "
                f"tokens in/out: {report.execution_metrics.input_tokens}/"
                f"{report.execution_metrics.output_tokens}, "
                f"retrieval: {report.execution_metrics.total_retrieval_calls}, "
                f"active seconds: {report.execution_metrics.active_processing_seconds}"
            ),
        ]
    )
    if report.execution_metrics.termination_reason:
        lines.append(f"Termination: {report.execution_metrics.termination_reason}")
    return "\n".join(lines)


def _section(title: str, findings) -> str:
    parts = ["", title, "-" * 40]
    if not findings:
        parts.append("  (none)")
        return "\n".join(parts)
    for f in findings:
        parts.append(
            f"  [{f.severity.value}] {f.finding_id} ({f.rule_id}): {f.title} — {f.status.value}"
        )
    return "\n".join(parts)


def format_report_json(report: ContractReport) -> str:
    return report.model_dump_json(indent=2)


def emit_report_stdout(
    report: ContractReport,
    *,
    as_json: bool = False,
) -> None:
    """Write human-readable or JSON report to stdout."""
    if as_json:
        sys.stdout.write(format_report_json(report))
    else:
        sys.stdout.write(format_report_terminal(report))
    sys.stdout.write("\n")


def write_report_to_path(
    report: ContractReport,
    path: str | Path,
    *,
    as_json: bool | None = None,
) -> None:
    target = Path(path)
    use_json = as_json if as_json is not None else target.suffix.lower() == ".json"
    content = format_report_json(report) if use_json else format_report_terminal(report)
    target.write_text(content + "\n", encoding="utf-8")