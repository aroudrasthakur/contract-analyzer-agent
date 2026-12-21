"""Background analysis jobs that invoke the existing LangGraph workflow."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from contract_analysis.api.storage import touch_upload_meta
from contract_analysis.core.config import Settings
from contract_analysis.core.models import AnalysisRunStatus, CompanyPolicy
from contract_analysis.graph.execution import resume_review, start_review
from contract_analysis.observability import ObservabilitySettings, create_tracer


@dataclass
class JobRecord:
    analysis_id: str
    status: str = "IN_PROGRESS"
    error: str | None = None
    task: asyncio.Task[Any] | None = None
    submission_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    resume_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class AnalysisJobs:
    """In-process job table. Checkpoint state remains the source of truth."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobRecord] = {}

    def get(self, analysis_id: str) -> JobRecord | None:
        return self._jobs.get(analysis_id)

    def ensure(self, analysis_id: str) -> JobRecord:
        record = self._jobs.get(analysis_id)
        if record is None:
            record = JobRecord(analysis_id=analysis_id)
            self._jobs[analysis_id] = record
        return record

    def running(self, analysis_id: str) -> bool:
        record = self._jobs.get(analysis_id)
        return bool(record and record.task is not None and not record.task.done())

    def drop(self, analysis_id: str) -> None:
        self._jobs.pop(analysis_id, None)

    async def cancel(self, analysis_id: str) -> None:
        record = self._jobs.get(analysis_id)
        if record is None:
            return
        task = record.task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        record.status = AnalysisRunStatus.INCOMPLETE.value
        record.error = None

    async def start(
        self,
        *,
        analysis_id: str,
        pdf_path: str,
        settings: Settings,
        company_policies: list[CompanyPolicy] | None,
        company_policy_path: str | None,
        review_model: Any | None = None,
    ) -> None:
        record = self.ensure(analysis_id)
        if self.running(analysis_id):
            raise RuntimeError("analysis already running")
        record.status = AnalysisRunStatus.IN_PROGRESS.value
        record.error = None

        async def _run() -> None:
            tracer = create_tracer(ObservabilitySettings.from_env())
            try:
                state = await start_review(
                    pdf_path=pdf_path,
                    settings=settings,
                    analysis_id=analysis_id,
                    company_policies=company_policies,
                    company_policy_path=company_policy_path,
                    interactive=False,
                    review_model=review_model,
                    tracer=tracer,
                )
                status = state.get("run_status")
                record.status = status.value if hasattr(status, "value") else str(status or "COMPLETE")
            except asyncio.CancelledError:
                record.status = AnalysisRunStatus.INCOMPLETE.value
                record.error = None
                raise
            except Exception as exc:  # noqa: BLE001 - job table records the failure
                record.status = AnalysisRunStatus.FAILED.value
                record.error = exc.__class__.__name__
            finally:
                tracer.flush()
                touch_upload_meta(settings, analysis_id)

        record.task = asyncio.create_task(_run())

    async def resume(
        self,
        *,
        analysis_id: str,
        decisions: list[dict[str, Any]],
        settings: Settings,
        review_model: Any | None = None,
    ) -> None:
        record = self.ensure(analysis_id)
        if record.resume_lock.locked() or self.running(analysis_id):
            raise RuntimeError("resume already in progress")
        await record.resume_lock.acquire()
        record.status = AnalysisRunStatus.IN_PROGRESS.value
        record.error = None

        async def _run() -> None:
            tracer = create_tracer(ObservabilitySettings.from_env())
            try:
                state = await resume_review(
                    analysis_id,
                    decisions,
                    settings=settings,
                    interactive=False,
                    review_model=review_model,
                    tracer=tracer,
                )
                status = state.get("run_status")
                record.status = status.value if hasattr(status, "value") else str(status or "COMPLETE")
            except asyncio.CancelledError:
                record.status = AnalysisRunStatus.INCOMPLETE.value
                record.error = None
                raise
            except Exception as exc:  # noqa: BLE001
                record.status = AnalysisRunStatus.FAILED.value
                record.error = exc.__class__.__name__
            finally:
                tracer.flush()
                touch_upload_meta(settings, analysis_id)
                record.resume_lock.release()

        record.task = asyncio.create_task(_run())
