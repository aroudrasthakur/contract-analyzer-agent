"""Cap repeated repairs of the same structured-output or validation error."""

from __future__ import annotations

import hashlib
from typing import Any

REPAIR_RETRY_CAP = 2
REPAIR_STOP_MESSAGE = "Review repair stopped after 2 retries of the same error."


def normalize_repair_text(value: str) -> str:
    return " ".join((value or "").split())


def fingerprint_repair(kind: str, error_text: str) -> str:
    payload = f"{kind}\n{normalize_repair_text(error_text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def clear_repair_state() -> dict[str, Any]:
    return {
        "repair_error_key": "",
        "repair_attempts": 0,
        "repair_exhausted": False,
        "repair_key_counts": {},
    }


def register_repair_attempt(
    context: dict[str, Any] | None,
    *,
    kind: str,
    error_text: str,
) -> tuple[dict[str, Any], bool]:
    """
    Record one repair for this error.

    The same error may be repaired twice. A third identical failure is exhausted.
    Counts are kept per error fingerprint so alternating errors cannot reset
    the cap and create an unbounded correction loop.
    """
    ctx = context if isinstance(context, dict) else {}
    key = fingerprint_repair(kind, error_text)
    previous_key = str(ctx.get("repair_error_key") or "")
    counts = {
        str(item_key): int(item_value)
        for item_key, item_value in dict(ctx.get("repair_key_counts") or {}).items()
    }
    consecutive = int(ctx.get("repair_attempts") or 0) if previous_key == key else 0
    total_for_key = int(counts.get(key) or 0)
    if consecutive >= REPAIR_RETRY_CAP or total_for_key >= REPAIR_RETRY_CAP:
        counts[key] = max(total_for_key, consecutive)
        return {
            "repair_error_key": key,
            "repair_attempts": max(consecutive, total_for_key),
            "repair_exhausted": True,
            "repair_key_counts": counts,
        }, True
    counts[key] = total_for_key + 1
    return {
        "repair_error_key": key,
        "repair_attempts": consecutive + 1,
        "repair_exhausted": False,
        "repair_key_counts": counts,
    }, False


def validation_repair_text(
    issue_ids: list[str],
    *,
    coverage_gaps: list[str] | None = None,
    investigation_finding_ids: list[str] | None = None,
) -> str:
    parts = [
        "issues:" + ",".join(sorted(item for item in issue_ids if item)),
        "gaps:" + ",".join(sorted(item for item in (coverage_gaps or []) if item)),
        "investigation:" + ",".join(sorted(item for item in (investigation_finding_ids or []) if item)),
    ]
    return "|".join(parts)
