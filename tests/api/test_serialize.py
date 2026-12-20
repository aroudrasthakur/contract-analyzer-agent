"""API serialization must tolerate partially revived checkpoint values."""

from __future__ import annotations

from contract_analysis.api.serialize import (
    history_row,
    serialize_analysis,
    serialize_document,
    serialize_report_view,
)
from contract_analysis.core.models import (
    Confidence,
    ContractClassification,
    ContractReport,
    ContractType,
    Document,
    ExecutionMetrics,
    ExtractionStatus,
    Finding,
    FindingStatus,
    Page,
    Severity,
)


def _document_id() -> str:
    return "a" * 64


def _classification() -> ContractClassification:
    return ContractClassification(
        primary_type=ContractType.SERVICE_AGREEMENT,
        confidence=Confidence.HIGH,
        explanation="Fictional services agreement.",
        evidence=[],
    )


def test_history_row_accepts_string_overall_status() -> None:
    finding = Finding.model_construct(
        finding_id="finding_fee",
        rule_id="FIN-01",
        title="Fee risk",
        observation="A fee clause may be incomplete.",
        status="RISK_IDENTIFIED",
        severity=Severity.MEDIUM,
        reasoning="The clause is incomplete.",
        evidence=[],
    )
    report = ContractReport.model_construct(
        analysis_id="analysis_partial",
        document_id=_document_id(),
        filename="fictional.pdf",
        classification=_classification(),
        executive_summary="Review incomplete.",
        financial_findings=[finding],
        execution_metrics=ExecutionMetrics(),
        overall_analysis_status="INCOMPLETE",
    )

    row = history_row(
        analysis_id="analysis_partial",
        state={"final_report": report, "run_status": "INCOMPLETE"},
        meta={"filename": "fictional.pdf", "created_at": "2026-12-18T00:00:00Z"},
    )

    assert row["overall_analysis_status"] == "INCOMPLETE"
    assert row["material_concerns"] == 1
    assert row["filename"] == "fictional.pdf"


def test_serialize_document_accepts_dict_pages() -> None:
    document = Document.model_construct(
        document_id=_document_id(),
        filename="fictional.pdf",
        page_count=1,
        pages=[
            {
                "page_number": 1,
                "text": "Customer shall pay a monthly fee.",
                "extraction_status": ExtractionStatus.COMPLETE,
            }
        ],
        extraction_warnings=[],
        extraction_warning_details=[],
    )

    payload = serialize_document(document)

    assert payload is not None
    assert payload["pages"][0]["page_number"] == 1
    assert payload["pages"][0]["extraction_status"] == "COMPLETE"
    assert "monthly fee" in payload["pages"][0]["text"]


def test_serialize_analysis_survives_partial_document_and_string_status() -> None:
    document = Document.model_construct(
        document_id=_document_id(),
        filename="fictional.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text="Customer shall pay a monthly fee.",
                extraction_status=ExtractionStatus.COMPLETE,
            ).model_dump()
        ],
        extraction_warnings=[],
        extraction_warning_details=[],
    )
    report = ContractReport.model_construct(
        analysis_id="analysis_partial",
        document_id=_document_id(),
        filename="fictional.pdf",
        classification=_classification(),
        executive_summary="Review incomplete.",
        execution_metrics=ExecutionMetrics(),
        overall_analysis_status="INCOMPLETE",
    )

    payload = serialize_analysis(
        {
            "analysis_id": "analysis_partial",
            "document": document,
            "final_report": report,
            "run_status": "INCOMPLETE",
            "findings": {},
            "human_review_items": {},
            "human_decisions": {},
        },
        analysis_id="analysis_partial",
    )

    assert payload["document"]["pages"][0]["extraction_status"] == "COMPLETE"
    assert payload["final_report"]["overall_analysis_status"] == "INCOMPLETE"
    assert payload["run_status"] == "INCOMPLETE"


def test_serialize_analysis_hides_provider_continuation_ids() -> None:
    payload = serialize_analysis(
        {
            "analysis_id": "analysis_partial",
            "run_status": "COMPLETE",
            "findings": {},
            "human_review_items": {},
            "human_decisions": {},
            "observability_context": {
                "analysis_id": "analysis_partial",
                "trace_id": "trace_public",
                "previous_response_id": "resp_secret",
                "prompt_cache_key": "analysis_partial",
            },
        },
        analysis_id="analysis_partial",
    )

    assert payload["observability_context"]["trace_id"] == "trace_public"
    assert "previous_response_id" not in payload["observability_context"]
    assert "prompt_cache_key" not in payload["observability_context"]


def test_serialize_report_view_accepts_dict_final_report() -> None:
    report = ContractReport(
        analysis_id="analysis_partial",
        document_id=_document_id(),
        filename="fictional.pdf",
        classification=_classification(),
        executive_summary="Review complete.",
        execution_metrics=ExecutionMetrics(),
        overall_analysis_status="COMPLETE",
    )

    payload = serialize_report_view(
        {
            "analysis_id": "analysis_partial",
            "final_report": report.model_dump(mode="json"),
            "run_status": "COMPLETE",
            "findings": {},
        }
    )

    assert payload is not None
    assert payload["report"]["analysis_id"] == "analysis_partial"
    assert payload["report"]["filename"] == "fictional.pdf"
