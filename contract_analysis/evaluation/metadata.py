"""Capture evaluation metadata without modifying production files."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from contract_analysis.evaluation.policies import repo_root


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def git_metadata(*, cwd: Path | None = None) -> dict[str, Any]:
    root = cwd or repo_root()
    commit = None
    dirty = None
    try:
        commit_result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if commit_result.returncode == 0:
            commit = (commit_result.stdout or "").strip() or None
        status_result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if status_result.returncode == 0:
            dirty = bool((status_result.stdout or "").strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def fingerprint_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def collect_evaluation_metadata(
    *,
    model: str,
    reasoning_effort: str,
    summary_model: str | None = None,
    human_decision_scenario: str,
    evaluation_policy_version: str,
    document_path: Path | None = None,
    company_policy_path: Path | None = None,
    provider_settings: dict[str, Any] | None = None,
    cwd: Path | None = None,
) -> dict[str, Any]:
    root = cwd or repo_root()
    prompt_path = root / "contract_analysis" / "agents" / "prompts.py"
    rulebook_path = root / "contract_analysis" / "rules" / "general_review_rules.yaml"
    schema_paths = [
        root / "contract_analysis" / "core" / "models.py",
        root / "contract_analysis" / "agents" / "review_schemas.py",
        root / "contract_analysis" / "agents" / "review_schema.py",
    ]
    metadata = {
        **git_metadata(cwd=root),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "summary_model": summary_model,
        "reviewer_prompt_hash": sha256_file(prompt_path) if prompt_path.is_file() else None,
        "rulebook_hash": sha256_file(rulebook_path) if rulebook_path.is_file() else None,
        "schema_fingerprint": fingerprint_files([path for path in schema_paths if path.is_file()]),
        "document_hash": sha256_file(document_path) if document_path and document_path.is_file() else None,
        "company_policy_hash": (
            sha256_file(company_policy_path) if company_policy_path and company_policy_path.is_file() else None
        ),
        "human_decision_scenario": human_decision_scenario,
        "evaluation_policy_version": evaluation_policy_version,
        "provider_settings": provider_settings or {},
    }
    return metadata
