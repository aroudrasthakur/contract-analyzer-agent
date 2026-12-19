"""Payload sanitization applied before any data is handed to LangSmith."""

from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Callable
from uuid import UUID

from pydantic import BaseModel

REDACTED = "[REDACTED]"
REDACTED_CONTENT = "[redacted:metadata-only]"

_METADATA_STRING_LIMIT = 256
_CONTENT_STRING_LIMIT = 20_000
_MAX_DEPTH = 12

_SECRET_VALUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"\blsv2_[A-Za-z0-9_]{8,}"),
    re.compile(r"\bls__[A-Za-z0-9_]{8,}"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=\-]+", re.IGNORECASE),
    re.compile(
        r"(?i)\b(api[_-]?key|secret|password|access[_-]?token|auth[_-]?token)\s*[:=]\s*[^\s,;]+"
    ),
)

_SECRET_KEY_SUBSTRINGS = (
    "api_key",
    "apikey",
    "api-key",
    "secret",
    "password",
    "passwd",
    "authorization",
    "cookie",
    "credential",
    "private_key",
    "access_key",
)
_SECRET_TOKEN_KEY = re.compile(r"(?:^|[_\-])token$", re.IGNORECASE)

# Keys whose values may carry contract text, prompts, model output, party
# names, financial amounts, or reviewer input. Blocked in metadata-only mode.
CONTENT_KEYS = frozenset(
    {
        "text",
        "texts",
        "exact_quote",
        "quote",
        "quotes",
        "query",
        "queries",
        "prompt",
        "prompts",
        "system_prompt",
        "user_prompt",
        "messages",
        "message",
        "content",
        "response",
        "completion",
        "output_text",
        "excerpt",
        "excerpts",
        "page_content",
        "documents",
        "heading",
        "title",
        "reasoning",
        "explanation",
        "observation",
        "objective",
        "rationale",
        "validation_feedback",
        "recommended_action",
        "implications",
        "missing_information",
        "criterion_text",
        "interpretation",
        "selected_interpretation",
        "alternative_interpretations",
        "justification",
        "reviewer",
        "decision_text",
        "affected_parties",
        "parties",
        "party_names",
        "amount",
        "amounts",
        "operands",
        "input_values",
        "calculation_result",
        "tool_args",
        "filename",
        "pdf_path",
        "path",
        "page_text",
        "contract_text",
        "full_contract_text",
        "tool_response",
        "tool_result",
        "tool_results",
        "graph_state",
        "evidence",
        "related_evidence",
        "conflicting_evidence",
        "findings",
        "messages_payload",
        "raw_response",
        "completion_text",
    }
)


def fingerprint(value: str, *, length: int = 16) -> str:
    """Stable, non-reversible fingerprint for queries/identifiers."""
    collapsed = re.sub(r"\s+", " ", value.strip().lower())
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()[:length]


def redact_secrets(text: str) -> str:
    for pattern in _SECRET_VALUE_PATTERNS:
        text = pattern.sub(REDACTED, text)
    return text


def is_secret_key(key: str) -> bool:
    lowered = key.lower()
    if any(part in lowered for part in _SECRET_KEY_SUBSTRINGS):
        return True
    return bool(_SECRET_TOKEN_KEY.search(lowered))


def _to_plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (UUID, Decimal)):
        return str(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return value


def sanitize_payload(data: Any, *, content_mode: bool, _depth: int = 0, _key: str = "") -> Any:
    """
    Recursively sanitize a trace payload.

    Always: credential-like keys are replaced and secret-looking substrings
    (``sk-...``, ``lsv2_...``, Bearer tokens) are scrubbed.
    Metadata-only mode additionally blocks content-bearing keys and truncates
    long free-text strings so raw contract content cannot leak through
    unexpected fields.
    """
    if _depth > _MAX_DEPTH:
        return REDACTED
    value = _to_plain(data)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if is_secret_key(key):
                cleaned[key] = REDACTED
                continue
            if not content_mode and key.lower() in CONTENT_KEYS:
                cleaned[key] = REDACTED_CONTENT
                continue
            cleaned[key] = sanitize_payload(
                item, content_mode=content_mode, _depth=_depth + 1, _key=key
            )
        return cleaned
    if isinstance(value, list):
        return [
            sanitize_payload(item, content_mode=content_mode, _depth=_depth + 1, _key=_key)
            for item in value
        ]
    if isinstance(value, str):
        scrubbed = redact_secrets(value)
        limit = _CONTENT_STRING_LIMIT if content_mode else _METADATA_STRING_LIMIT
        if len(scrubbed) > limit:
            if content_mode:
                return scrubbed[:limit] + f"...[truncated len={len(scrubbed)}]"
            return f"[redacted len={len(scrubbed)}]"
        return scrubbed
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return sanitize_payload(str(value), content_mode=content_mode, _depth=_depth + 1, _key=_key)


def make_anonymizer(*, content_mode: bool) -> Callable[[dict], dict]:
    """LangSmith ``Client(anonymizer=...)`` hook: last line of defense before upload."""

    def _anonymize(payload: dict) -> dict:
        try:
            result = sanitize_payload(payload, content_mode=content_mode)
        except Exception:  # noqa: BLE001 - never let sanitization failures leak raw data
            return {}
        return result if isinstance(result, dict) else {}

    return _anonymize
