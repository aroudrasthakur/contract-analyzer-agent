"""JSON projections of checkpointed review state for the HTTP API."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel

from contract_analysis.core.models import (
    ContractReport,
    Document,
    ExecutionMetrics,
    FindingRecord,
    HumanDecision,
    HumanReviewItem,
    VerificationResult,
    current_semantic_verification,
)
from contract_analysis.human_review.prepare import pending_review_items
from contract_analysis.human_review.serialize import review_item_to_payload
from contract_analysis.reporting.report import build_report_view
from contract_analysis.rules.registry import RULE_PREFIX_TO_CATEGORY, rule_prefix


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
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        inner = value.get("value", value.get("name"))
        return _enum(inner) if inner is not None else None
    raw = getattr(value, "value", None)
    if raw is not None and not isinstance(value, (bytes, bytearray)):
        return str(raw)
    return str(value)


def finding_category(rule_id: str) -> str:
    try:
        return RULE_PREFIX_TO_CATEGORY.get(rule_prefix(rule_id), "completeness")
    except ValueError:
        return "completeness"


def _as_model(value: Any, model: type[BaseModel]) -> Any:
    if value is None:
        return None
    payload: Any = value
    if isinstance(value, model):
        try:
            payload = value.model_dump()
        except Exception:
            return value
    if isinstance(payload, dict):
        try:
            return model.model_validate(payload)
        except Exception:
            return value if isinstance(value, model) else None
    return value if isinstance(value, model) else None


def _finding_status(finding: Any) -> str | None:
    if finding is None:
        return None
    if isinstance(finding, dict):
        return _enum(finding.get("status"))
    return _enum(getattr(finding, "status", None))


_CONCERN_STATUSES = {"RISK_IDENTIFIED", "AMBIGUOUS", "MISSING", "UNVERIFIED"}


def serialize_finding_record(
    record: FindingRecord,
    verification_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    finding = record.current
    payload = finding.model_dump(mode="json")
    stored = (verification_results or {}).get(finding.finding_id)
    parsed_results = {}
    if stored is not None:
        parsed = _as_model(stored, VerificationResult)
        if parsed is not None:
            parsed_results[finding.finding_id] = parsed
    verdict = current_semantic_verification(finding, parsed_results)
    payload["verification_status"] = verdict.value if verdict is not None else None
    payload["revision"] = record.current_revision
    payload["category"] = finding_category(finding.rule_id)
    return payload


def _page_payload(page: Any) -> dict[str, Any] | None:
    if isinstance(page, dict):
        return {
            "page_number": page.get("page_number"),
            "extraction_status": _enum(page.get("extraction_status")),
            "text": page.get("text") or "",
        }
    if page is None:
        return None
    return {
        "page_number": getattr(page, "page_number", None),
        "extraction_status": _enum(getattr(page, "extraction_status", None)),
        "text": getattr(page, "text", "") or "",
    }


def serialize_document(document: Document | None) -> dict[str, Any] | None:
    document = _as_model(document, Document)
    if document is None:
        return None
    details = []
    for item in document.extraction_warning_details:
        if isinstance(item, BaseModel):
            details.append(item.model_dump(mode="json"))
        elif isinstance(item, dict):
            details.append(item)
    pages = [payload for payload in (_page_payload(page) for page in document.pages) if payload]
    return {
        "document_id": document.document_id,
        "filename": document.filename,
        "page_count": document.page_count,
        "extraction_warnings": list(document.extraction_warnings),
        "extraction_warning_details": details,
        "pages": pages,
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
    normalized = dict(state)
    if document is not None:
        normalized["document"] = document
    findings = []
    verification_results = state.get("verification_results") or {}
    for record in (state.get("findings") or {}).values():
        parsed = _as_model(record, FindingRecord)
        if parsed is not None:
            try:
                findings.append(
                    serialize_finding_record(parsed, verification_results)
                )
            except Exception:
                continue
    try:
        pending = pending_review_items(normalized)  # type: ignore[arg-type]
    except Exception:
        pending = []
    report = _as_model(state.get("final_report"), ContractReport)
    metrics = _as_model(state.get("execution_metrics"), ExecutionMetrics)
    classification = state.get("classification")
    return {
        "analysis_id": state.get("analysis_id") or analysis_id,
        "architecture_version": state.get("architecture_version"),
        "run_status": _enum(state.get("run_status")),
        "phase": _enum(state.get("phase")),
        "document": serialize_document(document),
        "classification": _dump(classification),
        "rule_applicability": _dump(state.get("rule_applicability") or {}),
        "rule_outcomes": _dump(state.get("rule_outcomes") or {}),
        "review_rules": _dump(state.get("review_rules") or []),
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
        "execution_metrics": _dump(metrics) if metrics is not None else None,
        "final_report": _dump(report) if report is not None else None,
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


def coerce_report(value: Any) -> ContractReport | None:
    report = _as_model(value, ContractReport)
    return report if isinstance(report, ContractReport) else None


def serialize_report_view(state: dict[str, Any]) -> dict[str, Any] | None:
    report = coerce_report(state.get("final_report"))
    if report is None:
        return None
    normalized = dict(state)
    normalized["final_report"] = report
    try:
        view = build_report_view(normalized)  # type: ignore[arg-type]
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
                "highest_unresolved_severity": view.risk_detail.highest_unresolved_severity.value,
                "unresolved_severity_finding_ids": list(
                    view.risk_detail.unresolved_severity_finding_ids
                ),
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
    document = _as_model((state or {}).get("document"), Document)
    report = _as_model((state or {}).get("final_report"), ContractReport)
    filename = None
    if meta and meta.get("filename"):
        filename = meta.get("filename")
    elif document is not None:
        filename = document.filename
    concerns = 0
    if report is not None:
        concerns = sum(
            1
            for finding in (
                list(report.financial_findings)
                + list(report.obligations_findings)
                + list(report.legal_risk_findings)
                + list(report.lifecycle_findings)
                + list(report.completeness_findings)
            )
            if _finding_status(finding) in _CONCERN_STATUSES
        )
    elif state:
        for record in (state.get("findings") or {}).values():
            parsed = _as_model(record, FindingRecord)
            if parsed is not None:
                current = parsed.current
            elif isinstance(record, dict):
                current = record.get("current")
            else:
                current = getattr(record, "current", None)
            if _finding_status(current) in _CONCERN_STATUSES:
                concerns += 1
    overall = None
    if report is not None:
        overall = _enum(report.overall_analysis_status)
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
