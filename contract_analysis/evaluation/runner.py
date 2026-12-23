"""Configurable evaluation runner over the existing analysis entry points.

This module does not implement a separate contract-analysis pipeline. Live runs
call ``start_analysis`` / ``resume_analysis`` and therefore require a paid model
API. Tests must mock those entry points.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping
from uuid import uuid4

from contract_analysis.core.config import Settings
from contract_analysis.core.models import AnalysisRunStatus
from contract_analysis.evaluation.capture import capture_review_outputs
from contract_analysis.evaluation.human_scenarios import (
    build_scenario_decisions,
    load_human_scenario,
)
from contract_analysis.evaluation.metadata import collect_evaluation_metadata, sha256_file
from contract_analysis.evaluation.metrics import (
    extract_operational_metrics,
    measure_repeatability,
    summarize_runtime,
)
from contract_analysis.evaluation.policies import (
    DEFAULT_DATASET_DIR,
    expected_issues_from_key,
    load_dataset_manifest,
    load_golden_key,
    load_policy,
)
from contract_analysis.evaluation.scoring import score_run
from contract_analysis.graph.execution import (
    get_pending_human_review_items,
    get_review_metrics,
    resume_analysis,
    start_analysis,
)
from contract_analysis.rules import load_company_policies_as_core

StartFn = Callable[..., Any]
ResumeFn = Callable[..., Any]


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def unique_run_dir(base: Path, *, run_id: str | None = None) -> Path:
    identifier = run_id or f"eval-{_utc_stamp()}-{uuid4().hex[:8]}"
    path = base / identifier
    if path.exists():
        path = base / f"{identifier}-{uuid4().hex[:6]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def select_contracts(
    manifest: Mapping[str, Any],
    selected: list[str] | None,
) -> list[dict[str, Any]]:
    contracts = list(manifest.get("contracts") or [])
    if not selected or selected == ["all"]:
        return contracts
    wanted = {item.strip() for item in selected if item.strip()}
    chosen = []
    for entry in contracts:
        filename = str(entry.get("file") or "")
        stem = Path(filename).stem
        if filename in wanted or stem in wanted:
            chosen.append(entry)
    missing = wanted - {str(item.get("file")) for item in chosen} - {Path(str(item.get("file"))).stem for item in chosen}
    if missing:
        raise ValueError(f"unknown contracts: {sorted(missing)}")
    return chosen


def _status_value(value: Any) -> str:
    return str(getattr(value, "value", value) or "")


def _awaiting(state: Mapping[str, Any] | None) -> bool:
    if not state:
        return False
    return _status_value(state.get("run_status")) == AnalysisRunStatus.AWAITING_HUMAN.value


def evaluation_settings(
    *,
    session_dir: Path,
    model: str,
    reasoning_effort: str,
    summary_model: str | None = None,
    api_key: str = "evaluation-placeholder",
) -> Settings:
    return Settings(
        openai_api_key=api_key,
        contract_analysis_model=model,
        contract_analysis_summary_model=summary_model or "gpt-4.1-mini",
        contract_analysis_reasoning_effort=reasoning_effort,
        contract_analysis_db_path=session_dir / "checkpoints.sqlite",
        contract_analysis_log_path=session_dir / "trace.jsonl",
    )


async def run_one_session(
    *,
    pdf_path: Path,
    session_dir: Path,
    analysis_id: str,
    settings: Settings,
    scenario: Mapping[str, Any],
    company_policies: list[Any] | None = None,
    company_policy_path: Path | None = None,
    start_fn: StartFn = start_analysis,
    resume_fn: ResumeFn = resume_analysis,
    pending_fn: Callable[..., Any] = get_pending_human_review_items,
    metrics_fn: Callable[..., Any] = get_review_metrics,
    review_model: Any | None = None,
    summary_model: Any | None = None,
) -> dict[str, Any]:
    session_dir.mkdir(parents=True, exist_ok=True)
    settings.ensure_runtime_dirs()
    start_state = await start_fn(
        pdf_path=str(pdf_path),
        settings=settings,
        analysis_id=analysis_id,
        company_policies=company_policies,
        company_policy_path=str(company_policy_path) if company_policy_path else None,
        interactive=False,
        review_model=review_model,
        summary_model=summary_model,
    )
    awaiting = _awaiting(start_state)
    decisions: list[dict[str, Any]] = []
    final_state = start_state
    if awaiting and scenario.get("resume") is not False:
        pending = await pending_fn(analysis_id, settings=settings)
        if not pending:
            pending = list((start_state.get("human_review_items") or {}).values())
        decisions = build_scenario_decisions(scenario, pending)
        current = start_state
        guard = 0
        while _awaiting(current) and guard < 20:
            guard += 1
            pending = await pending_fn(analysis_id, settings=settings)
            if not pending:
                pending = list((current.get("human_review_items") or {}).values())
            decisions = build_scenario_decisions(scenario, pending)
            if not decisions:
                break
            current = await resume_fn(
                analysis_id,
                decisions,
                settings=settings,
                interactive=False,
                review_model=review_model,
                summary_model=summary_model,
            )
        final_state = current
        awaiting = _awaiting(final_state)
    capture = capture_review_outputs(
        start_state=start_state,
        final_state=final_state,
        awaiting_human=_awaiting(start_state),
    )
    public_metrics = {}
    try:
        public_metrics = await metrics_fn(analysis_id, settings=settings, state=final_state)
    except TypeError:
        public_metrics = await metrics_fn(analysis_id, settings=settings)
    except Exception:
        public_metrics = {}
    report = capture.get("final_report") or {}
    operational = extract_operational_metrics(report or {}, state=final_state, public_metrics=public_metrics)
    payload = {
        "analysis_id": analysis_id,
        "pdf_path": str(pdf_path),
        "document_hash": sha256_file(pdf_path) if pdf_path.is_file() else None,
        "human_decision_scenario": scenario.get("scenario_id"),
        "human_decisions_submitted": decisions,
        "capture": capture,
        "operational_metrics": operational,
        "public_metrics": public_metrics,
    }
    (session_dir / "session.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


async def run_evaluation(
    *,
    output_root: Path,
    contracts: list[str] | None = None,
    repeats: int = 1,
    model: str = "gpt-5.4-mini",
    reasoning_effort: str = "low",
    summary_model: str | None = None,
    company_policy_path: Path | None = None,
    human_scenario: str = "leave_unresolved",
    policy_name: str = "original",
    dataset_dir: Path | None = None,
    golden_key_path: Path | None = None,
    run_id: str | None = None,
    start_fn: StartFn = start_analysis,
    resume_fn: ResumeFn = resume_analysis,
    pending_fn: Callable[..., Any] = get_pending_human_review_items,
    metrics_fn: Callable[..., Any] = get_review_metrics,
    review_model: Any | None = None,
    summary_model_client: Any | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    dataset = dataset_dir or DEFAULT_DATASET_DIR
    manifest = load_dataset_manifest(dataset / "manifest.json")
    selected = select_contracts(manifest, contracts)
    policy = load_policy(policy_name)
    scenario = load_human_scenario(human_scenario)
    golden_key = load_golden_key(golden_key_path)
    run_dir = unique_run_dir(output_root, run_id=run_id)
    policies = None
    if company_policy_path is not None:
        policies = load_company_policies_as_core(company_policy_path)
    sessions: list[dict[str, Any]] = []
    for entry in selected:
        filename = str(entry["file"])
        pdf_path = dataset / filename
        if not pdf_path.is_file():
            raise FileNotFoundError(
                f"benchmark PDF is missing: {pdf_path}. Golden-set PDFs are local artifacts and are gitignored."
            )
        expected_hash = str(entry.get("sha256") or "")
        actual_hash = sha256_file(pdf_path)
        if expected_hash and actual_hash != expected_hash:
            raise ValueError(f"document hash mismatch for {filename}")
        for repeat_index in range(1, repeats + 1):
            analysis_id = f"eval-{Path(filename).stem}-r{repeat_index}-{uuid4().hex[:10]}"
            session_dir = run_dir / Path(filename).stem / f"repeat-{repeat_index}"
            settings = evaluation_settings(
                session_dir=session_dir,
                model=model,
                reasoning_effort=reasoning_effort,
                summary_model=summary_model,
                api_key=api_key or "evaluation-placeholder",
            )
            session = await run_one_session(
                pdf_path=pdf_path,
                session_dir=session_dir,
                analysis_id=analysis_id,
                settings=settings,
                scenario=scenario,
                company_policies=policies,
                company_policy_path=company_policy_path,
                start_fn=start_fn,
                resume_fn=resume_fn,
                pending_fn=pending_fn,
                metrics_fn=metrics_fn,
                review_model=review_model,
                summary_model=summary_model_client,
            )
            session["document"] = filename
            session["repeat_index"] = repeat_index
            session["metadata"] = collect_evaluation_metadata(
                model=model,
                reasoning_effort=reasoning_effort,
                summary_model=summary_model,
                human_decision_scenario=str(scenario.get("scenario_id")),
                evaluation_policy_version=policy.policy_version,
                document_path=pdf_path,
                company_policy_path=company_policy_path,
                provider_settings={
                    "model": model,
                    "reasoning_effort": reasoning_effort,
                    "summary_model": summary_model or "gpt-4.1-mini",
                },
            )
            expected = expected_issues_from_key(
                golden_key,
                policy_id=policy.policy_id,
                document=filename,
            )
            if expected:
                session["scores"] = score_run(
                    policy=policy,
                    expected_issues=expected,
                    final_findings=session["capture"]["final_findings"],
                    pre_human_findings=session["capture"]["pre_human_findings"],
                    human_review_items=list(
                        (session["capture"].get("human_review_items_final") or {}).values()
                    )
                    if isinstance(session["capture"].get("human_review_items_final"), dict)
                    else session["capture"].get("human_review_items_final") or [],
                ).model_dump(mode="json")
            else:
                session["scores"] = {
                    "scored": False,
                    "reason": "No golden key with expected findings was supplied. Policy metadata is not a substitute for expected issues.",
                }
            sessions.append(session)
            (session_dir / "session.json").write_text(
                json.dumps(session, indent=2, default=str), encoding="utf-8"
            )

    runtimes = [
        float(item["operational_metrics"]["active_seconds"])
        for item in sessions
        if item.get("operational_metrics", {}).get("active_seconds") is not None
    ]
    repeatability = []
    by_document: dict[str, list[Any]] = {}
    for session in sessions:
        by_document.setdefault(session["document"], []).append(session["capture"]["final_findings"])
    for document, runs in by_document.items():
        repeatability.append(measure_repeatability(document, runs).model_dump(mode="json"))

    summary = {
        "run_dir": str(run_dir),
        "policy": policy.model_dump(mode="json"),
        "human_decision_scenario": scenario.get("scenario_id"),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "repeats": repeats,
        "session_count": len(sessions),
        "runtime": summarize_runtime(runtimes).model_dump(mode="json"),
        "repeatability": repeatability,
        "golden_key_supplied": golden_key is not None,
        "notes": [
            "Original and expanded policies are scored separately.",
            "Live execution uses start_analysis/resume_analysis and a paid model API.",
            "Documented historical baseline figures are not new measurements.",
        ],
    }
    (run_dir / "run.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (run_dir / "sessions.json").write_text(json.dumps(sessions, indent=2, default=str), encoding="utf-8")
    return {"run_dir": str(run_dir), "summary": summary, "sessions": sessions}


def compare_run_directories(paths: list[Path]) -> dict[str, Any]:
    runs = []
    for path in paths:
        run_file = path / "run.json"
        if not run_file.is_file():
            raise FileNotFoundError(f"missing run.json in {path}")
        runs.append(json.loads(run_file.read_text(encoding="utf-8")))
    return {
        "run_count": len(runs),
        "runs": [
            {
                "run_dir": item.get("run_dir"),
                "policy": (item.get("policy") or {}).get("policy_version"),
                "model": item.get("model"),
                "reasoning_effort": item.get("reasoning_effort"),
                "human_decision_scenario": item.get("human_decision_scenario"),
                "runtime": item.get("runtime"),
                "golden_key_supplied": item.get("golden_key_supplied"),
            }
            for item in runs
        ],
    }
