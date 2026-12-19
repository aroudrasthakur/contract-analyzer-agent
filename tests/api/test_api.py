"""HTTP API tests against the existing review graph with a mocked model."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from contract_analysis.api.app import create_app
from contract_analysis.core.config import Settings
from tests.integration.review_helpers import (
    FakeReviewModel,
    assistant_json,
    complete_review_payload,
    finding_titled,
    human_ambiguity_payload,
    investigation_payload,
    write_contract_pdf,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "OPENAI_API_KEY": "sk-test-api-key",
            "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
            "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
            "CONTRACT_ANALYSIS_MODEL": "gpt-4.1-mini",
            "LANGSMITH_TRACING": "false",
        }
    )


async def _wait_for_status(
    client: AsyncClient,
    analysis_id: str,
    allowed: set[str],
    *,
    timeout: float = 20.0,
) -> dict:
    deadline = asyncio.get_event_loop().time() + timeout
    last: dict = {}
    while asyncio.get_event_loop().time() < deadline:
        response = await client.get(f"/api/analyses/{analysis_id}")
        assert response.status_code == 200
        last = response.json()
        if last.get("run_status") in allowed:
            return last
        await asyncio.sleep(0.1)
    raise AssertionError(f"timed out waiting for {allowed}; last={last.get('run_status')}")


@pytest.mark.asyncio
async def test_health_and_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    app = create_app(settings=_settings(tmp_path))
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/api/health")
        assert health.status_code == 200
        settings = await client.get("/api/settings")
        assert settings.status_code == 200
        payload = settings.json()
        assert payload["model"] == "gpt-4.1-mini"
        assert "api_key" not in payload
        assert payload["tracing"]["api_key"] in {None, "***"}


@pytest.mark.asyncio
async def test_rejects_non_pdf_upload(tmp_path: Path) -> None:
    app = create_app(settings=_settings(tmp_path), review_model=FakeReviewModel())
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/analyses",
            files={"contract": ("notes.txt", b"not a pdf", "text/plain")},
        )
        assert response.status_code == 400
        assert "PDF" in response.json()["detail"]


@pytest.mark.asyncio
async def test_upload_runs_graph_and_serves_document_report_metrics(tmp_path: Path) -> None:
    pdf_path = tmp_path / "source.pdf"
    write_contract_pdf(pdf_path)
    model = FakeReviewModel([assistant_json(complete_review_payload())])
    app = create_app(settings=_settings(tmp_path), review_model=model)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        empty = await client.get("/api/analyses")
        assert empty.status_code == 200
        assert empty.json()["analyses"] == []

        created = await client.post(
            "/api/analyses",
            files={"contract": ("services.pdf", pdf_path.read_bytes(), "application/pdf")},
        )
        assert created.status_code == 200
        analysis_id = created.json()["analysis_id"]
        assert created.json()["run_status"] == "IN_PROGRESS"

        state = await _wait_for_status(
            client,
            analysis_id,
            {"COMPLETE", "INCOMPLETE", "FAILED"},
        )
        assert state["run_status"] == "COMPLETE"
        assert state["document"]["page_count"] >= 1
        assert state["findings"]
        assert state["document_available"] is True

        document = await client.get(f"/api/analyses/{analysis_id}/document")
        assert document.status_code == 200
        assert document.content.startswith(b"%PDF")

        findings = await client.get(f"/api/analyses/{analysis_id}/findings")
        assert findings.status_code == 200
        assert findings.json()["findings"]
        assert findings.json()["findings"][0]["title"] == "Contracting parties identified"

        report = await client.get(f"/api/analyses/{analysis_id}/report")
        assert report.status_code == 200
        assert report.json()["view"]["report"]["analysis_id"] == analysis_id

        text_report = await client.get(f"/api/analyses/{analysis_id}/report", params={"format": "text"})
        assert text_report.status_code == 200
        assert text_report.json()["text"]

        metrics = await client.get(f"/api/analyses/{analysis_id}/metrics")
        assert metrics.status_code == 200
        body = metrics.json()
        assert body["model"] == "gpt-4.1-mini"
        assert "metrics" in body
        assert body["tracing_status"] == "disabled_by_config"
        assert body["trace_url"] is None

        history = await client.get("/api/analyses")
        rows = history.json()["analyses"]
        assert len(rows) == 1
        assert rows[0]["analysis_id"] == analysis_id
        assert rows[0]["filename"] == "services.pdf"

        missing = await client.get("/api/analyses/does-not-exist")
        assert missing.status_code == 404

        invalid = await client.get("/api/analyses/../secret")
        assert invalid.status_code in {400, 404}


@pytest.mark.asyncio
@pytest.mark.parametrize("decision_type", ["LEAVE_UNRESOLVED", "ACCEPT_INTERPRETATION", "PROVIDE_INTERPRETATION"])
async def test_human_review_resume_is_serialized(tmp_path: Path, decision_type: str) -> None:
    pdf_path = tmp_path / "source.pdf"
    write_contract_pdf(pdf_path)
    payload = human_ambiguity_payload()
    followup = (
        investigation_payload(
            investigation_question_id="Q-HUMAN",
            supported_interpretation="The cap includes the onboarding charge.",
            remaining_uncertainty="",
        )
        if decision_type == "PROVIDE_INTERPRETATION"
        else complete_review_payload()
    )
    model = FakeReviewModel(
        [
            assistant_json(payload),
            assistant_json(followup),
        ]
    )
    app = create_app(settings=_settings(tmp_path), review_model=model)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post(
            "/api/analyses",
            files={"contract": ("services.pdf", pdf_path.read_bytes(), "application/pdf")},
        )
        analysis_id = created.json()["analysis_id"]
        paused = await _wait_for_status(client, analysis_id, {"AWAITING_HUMAN", "FAILED"})
        assert paused["run_status"] == "AWAITING_HUMAN"
        assert paused["interrupted"] is True
        review = await client.get(f"/api/analyses/{analysis_id}/review")
        assert review.status_code == 200
        assert review.json()["interrupted"] is True
        pending = review.json()["pending_review_items"]
        assert pending
        review_id = pending[0]["review_item"]["review_id"]
        choices = pending[0]["review_item"]["alternative_interpretations"]
        selected = choices[0] if decision_type == "ACCEPT_INTERPRETATION" else (
            "The cap includes the onboarding charge." if decision_type == "PROVIDE_INTERPRETATION" else None
        )
        decision = {
            "review_id": review_id,
            "decision_type": decision_type,
            "selected_interpretation": selected,
            "justification": "Reviewer confirmed the appropriate treatment.",
            "reviewer": "reviewer-api",
        }

        duplicate_batch = await client.post(
            f"/api/analyses/{analysis_id}/resume", json={"decisions": [decision, decision]}
        )
        assert duplicate_batch.status_code == 400
        invalid = await client.post(
            f"/api/analyses/{analysis_id}/resume",
            json={"decisions": [{**decision, "reviewer": " "}]},
        )
        assert invalid.status_code == 400
        assert (await client.get(f"/api/analyses/{analysis_id}")).json()["interrupted"] is True

        first = await client.post(
            f"/api/analyses/{analysis_id}/resume",
            json={"decisions": [decision]},
        )
        assert first.status_code == 200
        second = await client.post(
            f"/api/analyses/{analysis_id}/resume",
            json={"decisions": [decision]},
        )
        assert second.status_code in {409, 400}

        finished = await _wait_for_status(
            client,
            analysis_id,
            {"COMPLETE", "INCOMPLETE", "AWAITING_HUMAN", "FAILED"},
        )
        assert finished["run_status"] in {"COMPLETE", "INCOMPLETE"}
        assert finished["interrupted"] is False
        assert len(finished["human_decisions"]) == 1
        recorded = finished["human_decisions"][0]
        assert recorded["review_id"] == review_id
        assert recorded["decision_type"] == decision_type
        assert recorded["selected_interpretation"] == selected
        assert recorded["reviewer"] == "reviewer-api"
        assert not finished["pending_review_items"]
        report = await client.get(f"/api/analyses/{analysis_id}/report")
        assert report.status_code == 200


def test_history_row_accepts_string_status_from_partial_checkpoint() -> None:
    from contract_analysis.api.serialize import history_row
    from contract_analysis.core.models import (
        ContractClassification,
        ContractReport,
        ContractType,
        Confidence,
        ExecutionMetrics,
        Finding,
        Severity,
        SpecialistRole,
    )

    finding = Finding.model_construct(
        finding_id="f1",
        task_id="review",
        agent_role=SpecialistRole.FINANCIAL,
        rule_id="FIN-01",
        title="Fee risk",
        observation="Fee is stated.",
        status="RISK_IDENTIFIED",
        severity=Severity.MEDIUM,
        reasoning="Stated fee.",
        evidence=[],
    )
    report = ContractReport.model_construct(
        analysis_id="hist-partial",
        document_id="ab" * 32,
        filename="contract.pdf",
        classification=ContractClassification(
            primary_type=ContractType.SERVICE_AGREEMENT,
            confidence=Confidence.HIGH,
            explanation="Services agreement.",
        ),
        executive_summary="Summary",
        financial_findings=[finding],
        execution_metrics=ExecutionMetrics(),
        overall_analysis_status="COMPLETE",
    )
    row = history_row(
        analysis_id="hist-partial",
        state={"final_report": report, "run_status": "COMPLETE"},
        meta={"filename": "contract.pdf"},
    )
    assert row["overall_analysis_status"] == "COMPLETE"
    assert row["material_concerns"] == 1

    dict_row = history_row(
        analysis_id="hist-dict",
        state={
            "final_report": {
                "overall_analysis_status": "INCOMPLETE",
                "financial_findings": [{"status": "AMBIGUOUS"}],
                "obligations_findings": [],
                "legal_risk_findings": [],
                "lifecycle_findings": [],
                "completeness_findings": [],
            }
        },
        meta=None,
    )
    assert dict_row["overall_analysis_status"] == "INCOMPLETE"
    assert dict_row["material_concerns"] == 1


def test_prepared_status_alone_is_not_a_graph_interrupt() -> None:
    from types import SimpleNamespace

    from contract_analysis.graph.execution import _interrupted

    prepared = SimpleNamespace(values={"run_status": "AWAITING_HUMAN"}, tasks=())
    paused = SimpleNamespace(tasks=(SimpleNamespace(interrupts=("review",)),))
    assert not _interrupted(prepared)
    assert _interrupted(paused)
