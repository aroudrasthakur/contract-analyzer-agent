"""Terminal and JSON report output helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from contract_analysis.core.models import ContractReport
from contract_analysis.reporting.view import ReportView


def format_report_terminal(
    report: ContractReport,
    *,
    view: ReportView | None = None,
) -> str:
    if view is not None:
        return format_report_view_terminal(view)
    lines = [
        "=" * 72,
        "CONTRACT ANALYSIS REPORT",
        "=" * 72,
        f"File: {report.filename}",
        f"Document ID: {report.document_id}",
        f"Analysis ID: {report.analysis_id}",
        f"Status: {report.overall_analysis_status.value}",
        f"Contract type: {report.classification.primary_type.value}",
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
    if report.verified_findings:
        lines.extend(["", "Verified findings", "-" * 40])
        for finding in report.verified_findings:
            lines.append(f"  {finding.finding_id}: {finding.title}")
    if report.unresolved_findings:
        lines.extend(["", "Unresolved findings", "-" * 40])
        for finding in report.unresolved_findings:
            lines.append(f"  {finding.finding_id}: {finding.title}")
    if report.extraction_warnings:
        lines.extend(["", "Extraction warnings", "-" * 40])
        for warning in report.extraction_warnings:
            lines.append(f"  - {warning}")
    if report.human_decisions:
        lines.extend(["", "Human review decisions", "-" * 40])
        for decision in report.human_decisions:
            selected = decision.selected_interpretation or "(none)"
            lines.append(
                f"  {decision.review_id}: {decision.decision_type.value} "
                f"by {decision.reviewer} — {decision.justification} "
                f"[interpretation: {selected}]"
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
                f"tool calls: {report.execution_metrics.tool_calls}, "
                f"active seconds: {report.execution_metrics.active_seconds}"
            ),
        ]
    )
    if report.execution_metrics.provider_error:
        lines.append(f"Provider error: {report.execution_metrics.provider_error}")
    return "\n".join(lines)


def format_report_view_terminal(view: ReportView) -> str:
    report = view.report
    lines = [
        "=" * 72,
        "CONTRACT ANALYSIS REPORT",
        "=" * 72,
        "1. Contract identification",
        f"  File: {report.filename}",
        f"  Document ID: {report.document_id}",
        f"  Analysis ID: {report.analysis_id}",
        "2. Document metadata",
        f"  Pages and extraction: {'; '.join(view.extraction_quality) or 'n/a'}",
        "3. Parties",
        "  " + (", ".join(view.parties) if view.parties else "(not identified)"),
        "4. Contract type",
        f"  {report.classification.primary_type.value} "
        f"(confidence {report.classification.confidence.value})",
        "5. Purpose and scope",
        f"  {view.purpose_and_scope or report.classification.explanation or '(not stated)'}",
        "6. Extraction quality and warnings",
    ]
    if view.extraction_quality or report.extraction_warnings:
        for item in view.extraction_quality:
            lines.append(f"  - {item}")
        for warning in report.extraction_warnings:
            lines.append(f"  - {warning}")
    else:
        lines.append("  (none)")
    lines.extend(
        [
            "7. Overall analysis status",
            f"  Execution status: {view.run_status.value}",
            f"  Analytical resolution status: {report.overall_analysis_status.value}",
            "8. Executive review summary",
            report.executive_summary,
            "9. Financial findings and calculations",
            _section_body(report.financial_findings),
        ]
    )
    if view.calculations:
        lines.append("  Calculations:")
        for calc in view.calculations:
            lines.append(f"    - {calc}")
    lines.extend(
        [
            "10. Lifecycle findings",
            _section_body(report.lifecycle_findings),
            "11. Party obligations",
            _section_body(report.obligations_findings),
            "12. Legal and commercial risk findings",
            _section_body(report.legal_risk_findings),
            "13. Completeness findings",
            _section_body(report.completeness_findings),
            "14. Rule-by-rule applicability and outcomes (rule coverage is not contractual correctness)",
        ]
    )
    if not report.rule_coverage:
        lines.append("  (none)")
    for entry in report.rule_coverage:
        lines.append(
            f"  {entry.rule_id}: evaluated={entry.evaluated} "
            f"findings={','.join(entry.finding_ids) or '-'} "
            f"({entry.status_summary})"
        )
    lines.append("15. Evidence references")
    if not view.evidence_references:
        lines.append("  (none)")
    for ref in view.evidence_references:
        lines.append(f"  - {ref}")
    lines.append("16. Verification outcomes")
    if not view.verification_outcomes:
        lines.append("  (none)")
    for outcome in view.verification_outcomes:
        lines.append(f"  - {outcome}")
    lines.append("17. Optional company-policy evaluations")
    if not view.company_policy_evaluations:
        lines.append("  (none)")
    for line in view.company_policy_evaluations:
        lines.append(f"  - {line}")
    lines.append("18. Unresolved material issues")
    if not view.unresolved_material_issues and not view.human_review_items:
        lines.append("  (none)")
    for issue in view.unresolved_material_issues:
        lines.append(f"  - {issue}")
    for item in view.human_review_items:
        lines.append(f"  - pending review {item.review_id}: {item.title}")
    lines.append("19. Human interpretations and decisions")
    if not view.human_decisions:
        lines.append("  (none)")
    for decision in view.human_decisions:
        selected = decision.selected_interpretation or "(none)"
        lines.append(
            f"  - {decision.review_id}: {decision.decision_type.value}; "
            f"interpretation={selected}; {decision.justification}"
        )
    lines.append("20. Execution metrics")
    if view.extra_metrics:
        for key in sorted(view.extra_metrics):
            lines.append(f"  {key}: {view.extra_metrics[key]}")
    else:
        lines.append(
            f"  LLM calls: {report.execution_metrics.llm_calls}, "
            f"tokens in/out: {report.execution_metrics.input_tokens}/"
            f"{report.execution_metrics.output_tokens}"
        )
    if view.risk_detail is not None:
        detail = view.risk_detail
        lines.append("Risk aggregation")
        lines.append(
            "  highest substantiated commercial risk: "
            f"{detail.aggregation.overall_level.value}"
        )
        if detail.overall_level_finding_ids:
            lines.append(
                "  contributing findings: " + ", ".join(detail.overall_level_finding_ids)
            )
        lines.append(
            "  highest unresolved material issue severity: "
            f"{detail.highest_unresolved_severity.value}"
        )
        if detail.unresolved_severity_finding_ids:
            lines.append(
                "  unresolved contributing findings: "
                + ", ".join(detail.unresolved_severity_finding_ids)
            )
        if detail.partially_supported_risk_ids:
            lines.append(
                "  partially supported potential risks: "
                + ", ".join(detail.partially_supported_risk_ids)
            )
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


def _section_body(findings) -> str:
    if not findings:
        return "  (none)"
    parts = []
    for f in findings:
        parts.append(
            f"  [{f.severity.value}] {f.finding_id} ({f.rule_id}): {f.title} — {f.status.value}"
        )
    return "\n".join(parts)


def format_report_json(report: ContractReport, *, view: ReportView | None = None) -> str:
    if view is None:
        return report.model_dump_json(indent=2)
    payload = {
        "report": json.loads(report.model_dump_json()),
        "run_status": view.run_status.value,
        "parties": view.parties,
        "purpose_and_scope": view.purpose_and_scope,
        "extraction_quality": view.extraction_quality,
        "evidence_references": view.evidence_references,
        "verification_outcomes": view.verification_outcomes,
        "company_policy_evaluations": view.company_policy_evaluations,
        "unresolved_material_issues": view.unresolved_material_issues,
        "human_review_items": [
            item.model_dump(mode="json") for item in view.human_review_items
        ],
        "calculations": view.calculations,
        "extra_metrics": view.extra_metrics,
        "findings_by_category": {
            category: [f.model_dump(mode="json") for f in findings]
            for category, findings in view.findings_by_category.items()
        },
    }
    if view.risk_detail is not None:
        payload["risk_aggregation"] = {
            "overall_level": view.risk_detail.aggregation.overall_level.value,
            "overall_level_finding_ids": view.risk_detail.overall_level_finding_ids,
            "highest_unresolved_severity": view.risk_detail.highest_unresolved_severity.value,
            "unresolved_severity_finding_ids": view.risk_detail.unresolved_severity_finding_ids,
            "supported_risk_ids": view.risk_detail.supported_risk_ids,
            "partially_supported_risk_ids": view.risk_detail.partially_supported_risk_ids,
            "unsupported_claim_ids": view.risk_detail.unsupported_claim_ids,
            "unresolved_ambiguity_ids": view.risk_detail.unresolved_ambiguity_ids,
            "missing_information_ids": view.risk_detail.missing_information_ids,
            "counts_by_severity": view.risk_detail.aggregation.counts_by_severity,
            "counts_by_category": view.risk_detail.aggregation.counts_by_role,
        }
    return json.dumps(payload, indent=2)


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
