"""LangSmith observability configuration (optional; disabled by default)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlparse

from pydantic import SecretStr

from contract_analysis.core.config import load_env_files

DEFAULT_PROJECT = "contract-analysis"
DEFAULT_ENDPOINT = "https://api.smith.langchain.com"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _flag(env: Mapping[str, str], key: str) -> bool:
    return env.get(key, "").strip().lower() in _TRUE_VALUES


class TracingStatus:
    ENABLED = "enabled"
    DISABLED_BY_CONFIG = "disabled_by_config"
    MISSING_API_KEY = "missing_api_key"
    INVALID_API_KEY = "invalid_api_key_format"
    INVALID_ENDPOINT = "invalid_endpoint"
    CLIENT_INIT_FAILED = "client_init_failed"
    SDK_UNAVAILABLE = "langsmith_sdk_unavailable"


@dataclass(frozen=True)
class ObservabilitySettings:
    """
    LangSmith settings read from ``LANGSMITH_*`` and ``CONTRACT_ANALYSIS_TRACE_CONTENT``.

    Tracing is requested only when ``LANGSMITH_TRACING`` is truthy. Content
    capture (raw contract text, prompts, quotes) requires the separate
    ``CONTRACT_ANALYSIS_TRACE_CONTENT=true`` opt-in.
    """

    tracing_requested: bool = False
    api_key: SecretStr | None = field(default=None, repr=False)
    project: str = DEFAULT_PROJECT
    endpoint: str = DEFAULT_ENDPOINT
    trace_content: bool = False

    @classmethod
    def disabled(cls) -> ObservabilitySettings:
        return cls()

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> ObservabilitySettings:
        if environ is None:
            load_env_files()
        env = dict(os.environ if environ is None else environ)
        raw_key = env.get("LANGSMITH_API_KEY", "").strip()
        return cls(
            tracing_requested=_flag(env, "LANGSMITH_TRACING"),
            api_key=SecretStr(raw_key) if raw_key else None,
            project=env.get("LANGSMITH_PROJECT", "").strip() or DEFAULT_PROJECT,
            endpoint=env.get("LANGSMITH_ENDPOINT", "").strip() or DEFAULT_ENDPOINT,
            trace_content=_flag(env, "CONTRACT_ANALYSIS_TRACE_CONTENT"),
        )

    def status(self) -> str:
        """Resolve whether tracing can be enabled; never raises."""
        if not self.tracing_requested:
            return TracingStatus.DISABLED_BY_CONFIG
        key = self.api_key.get_secret_value() if self.api_key else ""
        if not key:
            return TracingStatus.MISSING_API_KEY
        if any(ch.isspace() for ch in key) or len(key) < 8:
            return TracingStatus.INVALID_API_KEY
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return TracingStatus.INVALID_ENDPOINT
        return TracingStatus.ENABLED

    @property
    def content_mode(self) -> str:
        return "full" if self.trace_content else "metadata"

    def redacted(self) -> dict[str, object]:
        return {
            "tracing_requested": self.tracing_requested,
            "api_key": "***" if self.api_key else None,
            "project": self.project,
            "endpoint": self.endpoint,
            "trace_content": self.trace_content,
            "status": self.status(),
        }
