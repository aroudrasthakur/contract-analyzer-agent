"""Capture provider-reported token usage from LangChain model callbacks.

Structured-output runnables return parsed Pydantic objects, which drop the
provider ``usage`` block. This handler reads it from ``on_llm_end`` without
changing the value returned to callers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler


@dataclass
class ProviderUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    model_name: str | None = None
    finish_reason: str | None = None

    @property
    def available(self) -> bool:
        return self.input_tokens is not None or self.output_tokens is not None

    def as_usage_metadata(self) -> dict[str, Any] | None:
        if not self.available:
            return None
        inp = self.input_tokens or 0
        out = self.output_tokens or 0
        usage: dict[str, Any] = {
            "input_tokens": inp,
            "output_tokens": out,
            "total_tokens": self.total_tokens if self.total_tokens is not None else inp + out,
        }
        if self.cached_input_tokens:
            usage["input_token_details"] = {"cache_read": self.cached_input_tokens}
        return usage


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def usage_from_message(message: Any) -> ProviderUsage:
    """Extract provider usage from an ``AIMessage``-like object."""
    usage = ProviderUsage()
    meta = getattr(message, "usage_metadata", None)
    if meta:
        get = meta.get if isinstance(meta, dict) else lambda k, d=None: getattr(meta, k, d)
        usage.input_tokens = _int_or_none(get("input_tokens"))
        usage.output_tokens = _int_or_none(get("output_tokens"))
        usage.total_tokens = _int_or_none(get("total_tokens"))
        details = get("input_token_details") or {}
        if isinstance(details, dict):
            usage.cached_input_tokens = _int_or_none(details.get("cache_read"))
    response_meta = getattr(message, "response_metadata", None) or {}
    if isinstance(response_meta, dict):
        if not usage.available:
            token_usage = response_meta.get("token_usage") or response_meta.get("usage") or {}
            if isinstance(token_usage, dict):
                usage.input_tokens = _int_or_none(token_usage.get("prompt_tokens"))
                usage.output_tokens = _int_or_none(token_usage.get("completion_tokens"))
                usage.total_tokens = _int_or_none(token_usage.get("total_tokens"))
        usage.model_name = response_meta.get("model_name") or response_meta.get("model")
        usage.finish_reason = response_meta.get("finish_reason")
    return usage


class UsageCaptureHandler(BaseCallbackHandler):
    """Inline callback recording the provider usage of the last model call."""

    run_inline = True
    raise_error = False

    def __init__(self) -> None:
        super().__init__()
        self.usage = ProviderUsage()

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            generations = getattr(response, "generations", None) or []
            message = None
            if generations and generations[0]:
                message = getattr(generations[0][0], "message", None)
            captured = usage_from_message(message) if message is not None else ProviderUsage()
            llm_output = getattr(response, "llm_output", None) or {}
            if not captured.available and isinstance(llm_output, dict):
                token_usage = llm_output.get("token_usage") or {}
                if isinstance(token_usage, dict):
                    captured.input_tokens = _int_or_none(token_usage.get("prompt_tokens"))
                    captured.output_tokens = _int_or_none(token_usage.get("completion_tokens"))
                    captured.total_tokens = _int_or_none(token_usage.get("total_tokens"))
            if captured.model_name is None and isinstance(llm_output, dict):
                captured.model_name = llm_output.get("model_name")
            self.usage = captured
        except Exception:  # noqa: BLE001 - usage capture is best effort
            return
