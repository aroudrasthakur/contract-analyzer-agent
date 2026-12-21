"""Risk aggregation and contract report generation."""

from contract_analysis.reporting.format import (
    emit_report_stdout,
    format_report_json,
    format_report_terminal,
    format_report_view_terminal,
    write_report_to_path,
)
from contract_analysis.reporting.llm_summary import (
    build_summary_payload,
    rewrite_executive_summary,
)
from contract_analysis.reporting.report import build_report, build_report_view
from contract_analysis.reporting.risks import (
    DetailedRiskAggregation,
    aggregate_risks,
    aggregate_risks_detailed,
)
from contract_analysis.reporting.status import determine_overall_status, determine_run_status
from contract_analysis.reporting.view import ReportView

__all__ = [
    "DetailedRiskAggregation",
    "ReportView",
    "aggregate_risks",
    "aggregate_risks_detailed",
    "build_report",
    "build_summary_payload",
    "rewrite_executive_summary",
    "build_report_view",
    "determine_overall_status",
    "determine_run_status",
    "emit_report_stdout",
    "format_report_json",
    "format_report_terminal",
    "format_report_view_terminal",
    "write_report_to_path",
]
