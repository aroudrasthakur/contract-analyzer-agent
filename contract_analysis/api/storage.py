"""Uploaded contract files stored under the runtime directory."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contract_analysis.core.config import Settings

_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def is_safe_analysis_id(analysis_id: str) -> bool:
    return bool(_SAFE_ID.match(analysis_id))


def uploads_root(settings: Settings) -> Path:
    return settings.contract_analysis_db_path.parent / "uploads"


def analysis_dir(settings: Settings, analysis_id: str) -> Path:
    if not _SAFE_ID.match(analysis_id):
        raise ValueError("invalid analysis identifier")
    return uploads_root(settings) / analysis_id


def contract_pdf_path(settings: Settings, analysis_id: str) -> Path:
    return analysis_dir(settings, analysis_id) / "contract.pdf"


def policy_path(settings: Settings, analysis_id: str) -> Path:
    return analysis_dir(settings, analysis_id) / "company_policy.yaml"


def meta_path(settings: Settings, analysis_id: str) -> Path:
    return analysis_dir(settings, analysis_id) / "meta.json"


def write_upload_meta(
    settings: Settings,
    analysis_id: str,
    *,
    filename: str,
    size_bytes: int,
    policy_filename: str | None = None,
    created_at: str | None = None,
    updated_at: str | None = None,
) -> dict[str, Any]:
    directory = analysis_dir(settings, analysis_id)
    directory.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "analysis_id": analysis_id,
        "filename": filename,
        "size_bytes": size_bytes,
        "policy_filename": policy_filename,
        "created_at": created_at or now,
        "updated_at": updated_at or now,
    }
    meta_path(settings, analysis_id).write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    return payload


def touch_upload_meta(settings: Settings, analysis_id: str) -> None:
    meta = read_upload_meta(settings, analysis_id)
    if meta is None:
        return
    write_upload_meta(
        settings,
        analysis_id,
        filename=str(meta.get("filename") or "contract.pdf"),
        size_bytes=int(meta.get("size_bytes") or 0),
        policy_filename=meta.get("policy_filename"),
        created_at=str(meta.get("created_at") or datetime.now(timezone.utc).isoformat()),
        updated_at=datetime.now(timezone.utc).isoformat(),
    )


def read_upload_meta(settings: Settings, analysis_id: str) -> dict[str, Any] | None:
    path = meta_path(settings, analysis_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def delete_upload_dir(settings: Settings, analysis_id: str) -> None:
    directory = analysis_dir(settings, analysis_id)
    if directory.is_dir():
        shutil.rmtree(directory)


def list_upload_ids(settings: Settings) -> list[str]:
    root = uploads_root(settings)
    if not root.is_dir():
        return []
    ids: list[str] = []
    for child in root.iterdir():
        if child.is_dir() and _SAFE_ID.match(child.name):
            ids.append(child.name)
    return ids
