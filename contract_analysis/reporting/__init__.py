"""Risk aggregation and contract report generation."""

from contract_analysis.reporting.format import (
    emit_report_stdout,
    format_report_json,
    format_report_terminal,
    write_report_to_path,
)
from contract_analysis.reporting.report import build_report
from contract_analysis.reporting.risks import (
    DetailedRiskAggregation,
    aggregate_risks,
    aggregate_risks_detailed,
)
from contract_analysis.reporting.status import determine_overall_status

__all__ = [
    "DetailedRiskAggregation",
    "aggregate_risks",
    "aggregate_risks_detailed",
    "build_report",
    "determine_overall_status",
    "emit_report_stdout",
    "format_report_json",
    "format_report_terminal",
    "write_report_to_path",
]