"""FastAPI application exposing the existing contract review workflow."""

from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from contract_analysis.api.events import read_activity
from contract_analysis.api.jobs import AnalysisJobs
from contract_analysis.api.serialize import (
    coerce_report,
    history_row,
    serialize_analysis,
    serialize_report_view,
)
from contract_analysis.api.storage import (
    analysis_dir,
    contract_pdf_path,
    delete_upload_dir,
    is_safe_analysis_id,
    list_upload_ids,
    policy_path,
    read_upload_meta,
    write_upload_meta,
)
from contract_analysis.core.config import ConfigurationError, Settings, load_env_files
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import AnalysisRunStatus
from contract_analysis.core.state import new_analysis_id
from contract_analysis.graph.execution import (
    get_review_metrics,
    get_review_state,
    is_review_interrupted,
    is_terminal_run_status,
    mark_review_cancelled,
    read_review_snapshot,
    run_status_value,
)
from contract_analysis.human_review.decisions import (
    HumanDecisionValidationError,
    validate_human_decision,
)
from contract_analysis.human_review.prepare import pending_review_items
from contract_analysis.observability.config import ObservabilitySettings
from contract_analysis.reporting.format import format_report_json, format_report_terminal
from contract_analysis.reporting.report import build_report_view
from contract_analysis.rules.policies import PolicyLoadError, load_company_policies_as_core
from contract_analysis.runtime.checkpoints import (
    CheckpointFactory,
    clear_analysis_thread,
    list_review_thread_ids,
    list_review_thread_updated_at,
    load_latest_review_states_async,
)

_MAX_PDF_BYTES = 40 * 1024 * 1024
_MAX_POLICY_BYTES = 1 * 1024 * 1024


class ResumeDecision(BaseModel):
    review_id: str
    decision_type: str
    selected_interpretation: str | None = None
    justification: str
    reviewer: str
    timestamp: str | None = None


class ResumeRequest(BaseModel):
    decisions: list[ResumeDecision] = Field(min_length=1)


def _cors_origins() -> list[str]:
    raw = os.environ.get("CONTRACT_ANALYSIS_CORS_ORIGINS", "").strip()
    if raw:
        return [item.strip() for item in raw.split(",") if item.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]


def create_app(
    *,
    settings: Settings | None = None,
    review_model: Any | None = None,
) -> FastAPI:
    load_env_files()
    app = FastAPI(title="Contract Analysis", docs_url=None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    jobs = AnalysisJobs()
    app.state.settings = settings
    app.state.review_model = review_model
    app.state.jobs = jobs

    def current_settings() -> Settings:
        if app.state.settings is not None:
            return app.state.settings
        try:
            return Settings.from_env()
        except ConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    def require_id(analysis_id: str) -> str:
        if not is_safe_analysis_id(analysis_id):
            raise HTTPException(status_code=400, detail="Invalid analysis identifier.")
        return analysis_id

    async def load_snapshot(analysis_id: str) -> tuple[dict[str, Any] | None, bool]:
        settings_obj = current_settings()
        require_id(analysis_id)
        state, interrupted, error = await read_review_snapshot(analysis_id, settings=settings_obj)
        if error:
            raise HTTPException(status_code=409, detail=error)
        return (dict(state) if state is not None else None), interrupted

    async def load_state(analysis_id: str) -> dict[str, Any] | None:
        state, _interrupted = await load_snapshot(analysis_id)
        return state

    async def apply_execution_status(
        analysis_id: str,
        state: dict[str, Any] | None,
        payload: dict[str, Any],
        settings_obj: Settings,
        interrupted: bool = False,
    ) -> None:
        # A prepared review package is not proof that LangGraph has interrupted.
        # The snapshot reader already confirmed the persisted interrupt.
        job = jobs.get(analysis_id)
        checkpoint_status = payload.get("run_status")
        if jobs.running(analysis_id):
            payload["run_status"] = AnalysisRunStatus.IN_PROGRESS.value
            interrupted = False
        elif is_terminal_run_status(checkpoint_status):
            payload["run_status"] = run_status_value(checkpoint_status)
            interrupted = False
        elif job and job.error:
            payload.setdefault("errors", []).append(job.error)
            payload["run_status"] = (
                AnalysisRunStatus.AWAITING_HUMAN.value
                if interrupted else AnalysisRunStatus.FAILED.value
            )
        elif interrupted:
            payload["run_status"] = AnalysisRunStatus.AWAITING_HUMAN.value
        payload["interrupted"] = interrupted

    @app.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/settings")
    async def settings_view() -> dict[str, Any]:
        settings_obj = current_settings()
        obs = ObservabilitySettings.from_env()
        return {
            "model": settings_obj.contract_analysis_model,
            "reasoning_effort": settings_obj.contract_analysis_reasoning_effort,
            "recursion_limit": settings_obj.execution_limits.langgraph_recursion_limit,
            "llm_request_timeout_seconds": settings_obj.execution_limits.llm_request_timeout_seconds,
            "tracing": obs.redacted(),
        }

    @app.get("/api/analyses")
    async def list_analyses() -> dict[str, Any]:
        settings_obj = current_settings()
        ids = set(list_review_thread_ids(settings_obj)) | set(list_upload_ids(settings_obj))
        checkpoint_times = list_review_thread_updated_at(settings_obj)
        latest_states = await load_latest_review_states_async(settings_obj)
        rows: list[dict[str, Any]] = []
        for analysis_id in ids:
            meta = read_upload_meta(settings_obj, analysis_id)
            checkpoint_time = checkpoint_times.get(analysis_id)
            if checkpoint_time:
                meta = dict(meta or {})
                meta.setdefault("created_at", checkpoint_time)
                meta.setdefault("updated_at", checkpoint_time)
            state = latest_states.get(analysis_id)
            job = jobs.get(analysis_id)
            job_status = job.status if job and jobs.running(analysis_id) else None
            try:
                rows.append(
                    history_row(
                        analysis_id=analysis_id,
                        state=dict(state) if state else None,
                        meta=meta,
                        job_status=job_status,
                    )
                )
            except Exception:
                rows.append(
                    {
                        "analysis_id": analysis_id,
                        "filename": (meta or {}).get("filename"),
                        "created_at": (meta or {}).get("created_at"),
                        "updated_at": (meta or {}).get("updated_at")
                        or (meta or {}).get("created_at"),
                        "run_status": job_status,
                        "overall_analysis_status": None,
                        "material_concerns": 0,
                        "phase": None,
                    }
                )
        rows.sort(
            key=lambda item: item.get("updated_at") or item.get("created_at") or "",
            reverse=True,
        )
        return {"analyses": rows}

    @app.post("/api/analyses")
    async def create_analysis(
        contract: UploadFile = File(...),
        company_policy: UploadFile | None = File(None),
        analysis_id: str | None = Form(None),
    ) -> dict[str, Any]:
        settings_obj = current_settings()
        settings_obj.ensure_runtime_dirs()
        filename = Path(contract.filename or "contract.pdf").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Upload a PDF contract.")
        data = await contract.read()
        if not data:
            raise HTTPException(status_code=400, detail="The uploaded PDF is empty.")
        if len(data) > _MAX_PDF_BYTES:
            raise HTTPException(status_code=400, detail="The PDF exceeds the 40 MB upload limit.")
        if not data.startswith(b"%PDF"):
            raise HTTPException(status_code=400, detail="The uploaded file is not a PDF.")

        aid = (analysis_id or "").strip() or new_analysis_id(
            stable_id("pending", filename, uuid4().hex)
        )
        require_id(aid)
        existing = await get_review_state(aid, settings=settings_obj)
        if existing is not None or jobs.running(aid) or contract_pdf_path(settings_obj, aid).exists():
            raise HTTPException(
                status_code=409,
                detail="That analysis identifier already exists. Open it from history or choose another.",
            )

        pdf_path = contract_pdf_path(settings_obj, aid)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(data)

        policies = None
        stored_policy: str | None = None
        policy_name = None
        if company_policy is not None and company_policy.filename:
            policy_name = Path(company_policy.filename).name
            policy_bytes = await company_policy.read()
            if len(policy_bytes) > _MAX_POLICY_BYTES:
                raise HTTPException(status_code=400, detail="The company policy file is too large.")
            stored = policy_path(settings_obj, aid)
            stored.write_bytes(policy_bytes)
            stored_policy = str(stored)
            try:
                policies = load_company_policies_as_core(stored)
            except (PolicyLoadError, OSError, ValueError) as exc:
                for leftover in (pdf_path, stored):
                    leftover.unlink(missing_ok=True)
                analysis_dir(settings_obj, aid).rmdir()
                raise HTTPException(status_code=400, detail=f"Company policy could not be loaded: {exc}") from exc

        write_upload_meta(
            settings_obj,
            aid,
            filename=filename,
            size_bytes=len(data),
            policy_filename=policy_name,
        )
        await jobs.start(
            analysis_id=aid,
            pdf_path=str(pdf_path),
            settings=settings_obj,
            company_policies=policies,
            company_policy_path=stored_policy,
            review_model=app.state.review_model,
        )
        return {"analysis_id": aid, "run_status": AnalysisRunStatus.IN_PROGRESS.value}

    @app.get("/api/analyses/{analysis_id}")
    async def get_analysis(analysis_id: str) -> dict[str, Any]:
        settings_obj = current_settings()
        state, interrupted = await load_snapshot(analysis_id)
        job = jobs.get(analysis_id)
        if state is None and job is None and read_upload_meta(settings_obj, analysis_id) is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        payload = serialize_analysis(state, analysis_id=analysis_id)
        await apply_execution_status(analysis_id, state, payload, settings_obj, interrupted)
        payload["document_available"] = contract_pdf_path(settings_obj, analysis_id).is_file()
        meta = read_upload_meta(settings_obj, analysis_id)
        if meta:
            payload["upload"] = {
                "filename": meta.get("filename"),
                "size_bytes": meta.get("size_bytes"),
                "created_at": meta.get("created_at"),
                "policy_filename": meta.get("policy_filename"),
            }
        return payload

    @app.get("/api/analyses/{analysis_id}/events")
    async def analysis_events(analysis_id: str, request: Request) -> StreamingResponse:
        settings_obj = current_settings()

        async def generate():
            cursor = 0
            while True:
                if await request.is_disconnected():
                    break
                events, cursor = read_activity(
                    settings_obj.contract_analysis_log_path,
                    analysis_id,
                    after=cursor,
                )
                state = None
                interrupted = False
                try:
                    state, interrupted, error = await read_review_snapshot(
                        analysis_id, settings=settings_obj
                    )
                    if error:
                        state = None
                except Exception:
                    state = None
                    interrupted = False
                snapshot = serialize_analysis(dict(state) if state else None, analysis_id=analysis_id)
                snapshot["document_available"] = contract_pdf_path(settings_obj, analysis_id).is_file()
                meta = read_upload_meta(settings_obj, analysis_id)
                if meta:
                    snapshot["upload"] = {
                        "filename": meta.get("filename"),
                        "size_bytes": meta.get("size_bytes"),
                        "created_at": meta.get("created_at"),
                        "policy_filename": meta.get("policy_filename"),
                    }
                await apply_execution_status(
                    analysis_id, dict(state) if state else None, snapshot, settings_obj, interrupted
                )
                job = jobs.get(analysis_id)
                yield f"event: activity\ndata: {json.dumps({'events': events, 'state': snapshot}, default=str)}\n\n"
                status = snapshot.get("run_status")
                if (snapshot["interrupted"] or status in {
                    AnalysisRunStatus.COMPLETE.value,
                    AnalysisRunStatus.FAILED.value,
                    AnalysisRunStatus.INCOMPLETE.value,
                }) and not (job and jobs.running(analysis_id)):
                    yield "event: done\ndata: {}\n\n"
                    break
                await asyncio.sleep(1.0)

        return StreamingResponse(generate(), media_type="text/event-stream")

    @app.get("/api/analyses/{analysis_id}/document")
    async def get_document(analysis_id: str, download: bool = False) -> FileResponse:
        settings_obj = current_settings()
        require_id(analysis_id)
        path = contract_pdf_path(settings_obj, analysis_id)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="The original PDF is not available for this analysis.")
        meta = read_upload_meta(settings_obj, analysis_id) or {}
        filename = str(meta.get("filename") or "contract.pdf")
        return FileResponse(
            path,
            media_type="application/pdf",
            filename=filename,
            content_disposition_type="attachment" if download else "inline",
        )

    @app.get("/api/analyses/{analysis_id}/findings")
    async def get_findings(analysis_id: str) -> dict[str, Any]:
        state = await load_state(analysis_id)
        if state is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        payload = serialize_analysis(state, analysis_id=analysis_id)
        return {"analysis_id": analysis_id, "findings": payload["findings"]}

    @app.get("/api/analyses/{analysis_id}/review")
    async def get_review(analysis_id: str) -> dict[str, Any]:
        state, interrupted = await load_snapshot(analysis_id)
        if state is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        payload = serialize_analysis(state, analysis_id=analysis_id)
        await apply_execution_status(analysis_id, state, payload, current_settings(), interrupted)
        return {
            "analysis_id": analysis_id,
            "run_status": payload["run_status"],
            "pending_review_items": payload["pending_review_items"],
            "human_decisions": payload["human_decisions"],
            "interrupted": payload["interrupted"],
        }

    @app.post("/api/analyses/{analysis_id}/resume")
    async def resume_analysis_endpoint(analysis_id: str, body: ResumeRequest) -> dict[str, Any]:
        settings_obj = current_settings()
        state = await load_state(analysis_id)
        if state is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        record = jobs.ensure(analysis_id)
        async with record.submission_lock:
            if jobs.running(analysis_id):
                raise HTTPException(status_code=409, detail="An analysis or resume is already in progress.")
            state = await load_state(analysis_id)
            if state is None:
                raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
            if not await is_review_interrupted(analysis_id, settings=settings_obj):
                raise HTTPException(status_code=409, detail="The analysis has not paused for human review.")
            pending = {item.review_id: item for item in pending_review_items(state)}  # type: ignore[arg-type]
            if not pending:
                raise HTTPException(status_code=409, detail="This analysis is not awaiting human review.")
            ids = [decision.review_id for decision in body.decisions]
            if len(ids) != len(set(ids)):
                raise HTTPException(status_code=400, detail="A review item may only be submitted once.")
            if set(ids) != set(pending):
                raise HTTPException(
                    status_code=400,
                    detail="Submit a decision for every pending review item in one request.",
                )
            normalized: list[dict[str, Any]] = []
            for decision in body.decisions:
                item = pending.get(decision.review_id)
                if item is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Review item {decision.review_id!r} is not pending.",
                    )
                raw = decision.model_dump()
                raw["timestamp"] = decision.timestamp or datetime.now(timezone.utc).isoformat()
                try:
                    validated = validate_human_decision(raw, item)
                except (HumanDecisionValidationError, ValueError) as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                normalized.append(validated.model_dump(mode="json"))
            try:
                await jobs.resume(
                    analysis_id=analysis_id,
                    decisions=normalized,
                    settings=settings_obj,
                    review_model=app.state.review_model,
                )
            except RuntimeError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {
            "analysis_id": analysis_id,
            "run_status": AnalysisRunStatus.IN_PROGRESS.value,
            "resumed": True,
        }

    @app.post("/api/analyses/{analysis_id}/cancel")
    async def cancel_analysis(analysis_id: str) -> dict[str, Any]:
        settings_obj = current_settings()
        require_id(analysis_id)
        state = await load_state(analysis_id)
        job = jobs.get(analysis_id)
        upload = read_upload_meta(settings_obj, analysis_id)
        if state is None and job is None and upload is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        status = run_status_value((state or {}).get("run_status") or (job.status if job else "IN_PROGRESS"))
        if is_terminal_run_status(status) and not jobs.running(analysis_id):
            raise HTTPException(status_code=409, detail="Only an unfinished analysis can be cancelled.")
        await jobs.cancel(analysis_id)
        cancelled = await mark_review_cancelled(analysis_id, settings=settings_obj)
        return {
            "analysis_id": analysis_id,
            "run_status": run_status_value(cancelled.get("run_status")) or AnalysisRunStatus.INCOMPLETE.value,
            "cancelled": True,
        }

    @app.delete("/api/analyses/{analysis_id}")
    async def delete_analysis(analysis_id: str) -> dict[str, Any]:
        settings_obj = current_settings()
        require_id(analysis_id)
        state = await load_state(analysis_id)
        job = jobs.get(analysis_id)
        upload = read_upload_meta(settings_obj, analysis_id)
        if state is None and job is None and upload is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        if jobs.running(analysis_id):
            raise HTTPException(status_code=409, detail="Cancel the analysis before deleting it.")
        status = run_status_value((state or {}).get("run_status") or (job.status if job else ""))
        interrupted = await is_review_interrupted(analysis_id, settings=settings_obj) if state is not None else False
        unfinished = status in {
            AnalysisRunStatus.IN_PROGRESS.value,
            AnalysisRunStatus.AWAITING_HUMAN.value,
        } or (interrupted and not is_terminal_run_status(status))
        if unfinished:
            raise HTTPException(
                status_code=409,
                detail="Only a completed, incomplete, or failed analysis can be deleted.",
            )
        factory = CheckpointFactory(settings_obj)
        if factory.review_db_path.exists():
            async with factory.review_session() as checkpointer:
                await clear_analysis_thread(checkpointer, analysis_id, settings_obj)
        lock_path = settings_obj.contract_analysis_db_path.parent / f"{analysis_id}.v2.resume.lock"
        if lock_path.exists():
            lock_path.unlink(missing_ok=True)
        delete_upload_dir(settings_obj, analysis_id)
        jobs.drop(analysis_id)
        return {"analysis_id": analysis_id, "deleted": True}

    @app.get("/api/analyses/{analysis_id}/report")
    async def get_report(analysis_id: str, format: str = "json") -> Any:
        state = await load_state(analysis_id)
        if state is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        view_payload = serialize_report_view(state)
        report = coerce_report(state.get("final_report"))
        if view_payload is None or report is None:
            raise HTTPException(status_code=409, detail="A report is not available yet.")
        normalized = dict(state)
        normalized["final_report"] = report
        if format == "text":
            view = None
            try:
                view = build_report_view(normalized)  # type: ignore[arg-type]
            except Exception:
                view = None
            text = format_report_terminal(report, view=view)
            return {"analysis_id": analysis_id, "text": text, "view": view_payload}
        view = None
        try:
            view = build_report_view(normalized)  # type: ignore[arg-type]
        except Exception:
            view = None
        return {
            "analysis_id": analysis_id,
            "view": view_payload,
            "json": json.loads(format_report_json(report, view=view)),
        }

    @app.get("/api/analyses/{analysis_id}/metrics")
    async def get_metrics(analysis_id: str) -> dict[str, Any]:
        settings_obj = current_settings()
        state = await load_state(analysis_id)
        if state is None:
            raise HTTPException(status_code=404, detail="No analysis found for that identifier.")
        metrics = await get_review_metrics(analysis_id, settings=settings_obj, state=state)
        obs = ObservabilitySettings.from_env()
        context = state.get("observability_context") or {}
        trace_id = context.get("root_trace_id") or context.get("trace_id")
        trace_url = None
        if obs.status() == "enabled" and trace_id:
            trace_url = (
                f"https://smith.langchain.com/o/-/projects/p/{obs.project}?peek={trace_id}"
            )
        snapshot = (context.get("metrics_snapshot") or {}) if isinstance(context, dict) else {}
        return {
            "analysis_id": analysis_id,
            "model": settings_obj.contract_analysis_model,
            "metrics": metrics,
            "snapshot": snapshot,
            "trace_id": trace_id,
            "trace_url": trace_url,
            "tracing_status": obs.status(),
            "trace_content": obs.trace_content,
        }

    return app


app = create_app()
