"""JSON projections of checkpointed review state for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from contract_analysis.core.models import (
    ContractReport,
    Document,
    ExecutionMetrics,
    FindingRecord,
    HumanDecision,
    HumanReviewItem,
)
from contract_analysis.human_review.prepare import pending_review_items
from contract_analysis.human_review.serialize import review_item_to_payload
from contract_analysis.reporting.report import build_report_view
from contract_analysis.rules.registry import RULE_PREFIX_TO_CATEGORY, rule_prefix
from contract_analysis.validation.criterion_coverage import incomplete_criterion_ids


def _dump(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if hasattr(value, "value") and not isinstance(value, (str, bytes)):
        try:
            return value.value
        except Exception:
            return str(value)
    if isinstance(value, dict):
        return {str(key): _dump(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_dump(item) for item in value]
    return value


def _enum(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        nested = value.get("value")
        return str(nested) if nested is not None else None
    return value.value if hasattr(value, "value") and not isinstance(value, (str, bytes)) else str(value)


def _finding_status(finding: Any) -> str:
    if isinstance(finding, dict):
        return _enum(finding.get("status")) or ""
    return _enum(getattr(finding, "status", None)) or ""


_CONCERN_STATUSES = {"RISK_IDENTIFIED", "AMBIGUOUS", "MISSING", "UNVERIFIED"}


def finding_category(rule_id: str) -> str:
    try:
        return RULE_PREFIX_TO_CATEGORY.get(rule_prefix(rule_id), "completeness")
    except ValueError:
        return "completeness"


def _as_model(value: Any, model: type[BaseModel]) -> Any:
    if value is None:
        return None
    if isinstance(value, model):
        return value
    if isinstance(value, dict):
        try:
            return model.model_validate(value)
        except Exception:
            return None
    return None


def serialize_finding_record(record: FindingRecord) -> dict[str, Any]:
    finding = record.current
    payload = finding.model_dump(mode="json")
    payload["revision"] = record.current_revision
    payload["category"] = finding_category(finding.rule_id)
    return payload


def serialize_document(document: Document | None) -> dict[str, Any] | None:
    document = _as_model(document, Document)
    if document is None:
        return None
    return {
        "document_id": document.document_id,
        "filename": document.filename,
        "page_count": document.page_count,
        "extraction_warnings": list(document.extraction_warnings),
        "extraction_warning_details": [
            item.model_dump(mode="json") for item in document.extraction_warning_details
        ],
        "pages": [
            {
                "page_number": page.page_number,
                "extraction_status": page.extraction_status.value,
                "text": page.text,
            }
            for page in document.pages
        ],
    }


def serialize_review_item(item: HumanReviewItem, state: dict[str, Any]) -> dict[str, Any]:
    return review_item_to_payload(item, state)


def serialize_analysis(state: dict[str, Any] | None, *, analysis_id: str) -> dict[str, Any]:
    if not state:
        return {
            "analysis_id": analysis_id,
            "run_status": "IN_PROGRESS",
            "phase": None,
            "document": None,
            "findings": [],
            "errors": [],
        }
    document = _as_model(state.get("document"), Document)
    findings = []
    for record in (state.get("findings") or {}).values():
        parsed = _as_model(record, FindingRecord)
        if parsed is not None:
            findings.append(serialize_finding_record(parsed))
    pending = pending_review_items(state)  # type: ignore[arg-type]
    report = _as_model(state.get("final_report"), ContractReport)
    metrics = _as_model(state.get("execution_metrics"), ExecutionMetrics)
    classification = state.get("classification")
    decision = state.get("routing_decision")
    return {
        "analysis_id": state.get("analysis_id") or analysis_id,
        "architecture_version": state.get("architecture_version"),
        "run_status": _enum(state.get("run_status")),
        "analysis_diagnostics": {
            "reason_codes": list(getattr(decision, "reason_codes", []) or []),
            "incomplete_criterion_ids": incomplete_criterion_ids(state),
            "targeted_rounds": int(state.get("targeted_rounds") or 0),
        },
        "phase": _enum(state.get("phase")),
        "document": serialize_document(document),
        "classification": _dump(classification),
        "rule_applicability": _dump(state.get("rule_applicability") or {}),
        "rule_outcomes": _dump(state.get("rule_outcomes") or {}),
        "review_rules": _dump(state.get("review_rules") or []),
        "criterion_coverage": _dump(state.get("criterion_coverage") or {}),
        "criterion_assessments": _dump(state.get("criterion_assessments") or {}),
        "open_ended_review_status": state.get("open_ended_review_status") or "",
        "analysis_fingerprint": state.get("analysis_fingerprint") or "",
        "cache_status": state.get("cache_status") or "fresh",
        "findings": findings,
        "validation_issues": _dump(list((state.get("validation_issues") or {}).values())),
        "verification_results": _dump(state.get("verification_results") or {}),
        "human_review_items": [
            serialize_review_item(item, state)
            for item in (
                _as_model(raw, HumanReviewItem)
                for raw in (state.get("human_review_items") or {}).values()
            )
            if item is not None
        ],
        "pending_review_items": [serialize_review_item(item, state) for item in pending],
        "human_decisions": [
            decision.model_dump(mode="json")
            for decision in (
                _as_model(raw, HumanDecision)
                for raw in (state.get("human_decisions") or {}).values()
            )
            if decision is not None
        ],
        "execution_metrics": metrics.model_dump(mode="json") if metrics is not None else None,
        "final_report": report.model_dump(mode="json") if report is not None else None,
        "errors": list(state.get("errors") or []),
        "observability_context": _public_observability(state.get("observability_context") or {}),
        "recursion_limit": state.get("recursion_limit"),
        "company_policies": _dump(state.get("company_policies")),
    }


def _public_observability(context: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "analysis_id",
        "thread_id",
        "trace_id",
        "root_trace_id",
        "run_id",
        "trace_ids",
        "continuation_of_trace_id",
        "continuation_of_run_id",
        "correlation",
        "metrics_snapshot",
        "human_review_requested_at",
        "tracing_status",
    }
    return {key: context[key] for key in allowed if key in context}


def serialize_report_view(state: dict[str, Any]) -> dict[str, Any] | None:
    report = state.get("final_report")
    if not isinstance(report, ContractReport):
        return None
    try:
        view = build_report_view(state)  # type: ignore[arg-type]
    except Exception:
        return {"report": report.model_dump(mode="json")}
    return {
        "report": view.report.model_dump(mode="json"),
        "run_status": _enum(view.run_status),
        "parties": list(view.parties),
        "purpose_and_scope": view.purpose_and_scope,
        "extraction_quality": list(view.extraction_quality),
        "evidence_references": list(view.evidence_references),
        "verification_outcomes": list(view.verification_outcomes),
        "company_policy_evaluations": list(view.company_policy_evaluations),
        "unresolved_material_issues": list(view.unresolved_material_issues),
        "human_review_items": [item.model_dump(mode="json") for item in view.human_review_items],
        "human_decisions": [item.model_dump(mode="json") for item in view.human_decisions],
        "extra_metrics": dict(view.extra_metrics),
        "calculations": list(view.calculations),
        "findings_by_category": {
            key: [finding.model_dump(mode="json") for finding in findings]
            for key, findings in view.findings_by_category.items()
        },
        "risk_detail": (
            {
                "supported_risk_ids": list(view.risk_detail.supported_risk_ids),
                "partially_supported_risk_ids": list(view.risk_detail.partially_supported_risk_ids),
                "unsupported_claim_ids": list(view.risk_detail.unsupported_claim_ids),
                "unresolved_ambiguity_ids": list(view.risk_detail.unresolved_ambiguity_ids),
                "overall_level": view.risk_detail.aggregation.overall_level.value,
            }
            if view.risk_detail is not None
            else None
        ),
    }


def history_row(
    *,
    analysis_id: str,
    state: dict[str, Any] | None,
    meta: dict[str, Any] | None,
    job_status: str | None = None,
) -> dict[str, Any]:
    raw_report = (state or {}).get("final_report")
    document = _as_model((state or {}).get("document"), Document)
    report = _as_model(raw_report, ContractReport)
    filename = None
    if meta and meta.get("filename"):
        filename = meta.get("filename")
    elif document is not None:
        filename = document.filename
    concerns = 0
    report_findings: list[Any] = []
    if report is not None:
        report_findings = [
            *report.financial_findings,
            *report.obligations_findings,
            *report.legal_risk_findings,
            *report.lifecycle_findings,
            *report.completeness_findings,
        ]
    elif isinstance(raw_report, dict):
        for key in (
            "financial_findings",
            "obligations_findings",
            "legal_risk_findings",
            "lifecycle_findings",
            "completeness_findings",
        ):
            report_findings.extend(raw_report.get(key) or [])
    if report_findings:
        concerns = sum(1 for finding in report_findings if _finding_status(finding) in _CONCERN_STATUSES)
    elif state:
        for record in (state.get("findings") or {}).values():
            parsed = _as_model(record, FindingRecord)
            if parsed is not None and _finding_status(parsed.current) in _CONCERN_STATUSES:
                concerns += 1
            elif isinstance(record, dict):
                current = record.get("current") if isinstance(record.get("current"), dict) else record
                if _finding_status(current) in _CONCERN_STATUSES:
                    concerns += 1
    overall = None
    if report is not None:
        overall = _enum(report.overall_analysis_status)
    elif isinstance(raw_report, dict):
        overall = _enum(raw_report.get("overall_analysis_status"))
    return {
        "analysis_id": analysis_id,
        "filename": filename,
        "created_at": (meta or {}).get("created_at"),
        "updated_at": (meta or {}).get("updated_at") or (meta or {}).get("created_at"),
        "run_status": job_status or _enum((state or {}).get("run_status")),
        "overall_analysis_status": overall,
        "material_concerns": concerns,
        "phase": _enum((state or {}).get("phase")),
    }
