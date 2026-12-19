"""Richer report view assembled from frozen ContractReport fields plus state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from contract_analysis.core.models import (
    AnalysisRunStatus,
    ContractReport,
    Finding,
    HumanDecision,
    HumanReviewItem,
)
from contract_analysis.reporting.risks import DetailedRiskAggregation


@dataclass
class ReportView:
    """Terminal/JSON projection covering the required report sections."""

    report: ContractReport
    run_status: AnalysisRunStatus
    parties: list[str] = field(default_factory=list)
    purpose_and_scope: str = ""
    extraction_quality: list[str] = field(default_factory=list)
    evidence_references: list[str] = field(default_factory=list)
    verification_outcomes: list[str] = field(default_factory=list)
    company_policy_evaluations: list[str] = field(default_factory=list)
    unresolved_material_issues: list[str] = field(default_factory=list)
    human_review_items: list[HumanReviewItem] = field(default_factory=list)
    human_decisions: list[HumanDecision] = field(default_factory=list)
    extra_metrics: dict[str, Any] = field(default_factory=dict)
    risk_detail: DetailedRiskAggregation | None = None
    findings_by_category: dict[str, list[Finding]] = field(default_factory=dict)
    calculations: list[str] = field(default_factory=list)
