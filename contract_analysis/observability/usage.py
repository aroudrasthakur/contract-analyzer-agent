"""Capture provider-reported token usage from LangChain callbacks and the OpenAI SDK.

Structured-output runnables return parsed Pydantic objects, which drop the
provider ``usage`` block. This handler reads it from ``on_llm_end`` without
changing the value returned to callers.

Unknown token counts stay ``None``. Cached and reasoning tokens are recorded
when the provider supplies them and are not added on top of aggregate usage.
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
    reasoning_tokens: int | None = None
    model_name: str | None = None
    finish_reason: str | None = None

    @property
    def available(self) -> bool:
        return self.input_tokens is not None or self.output_tokens is not None

    def as_usage_metadata(self) -> dict[str, Any] | None:
        """LangSmith usage payload. Missing aggregates stay omitted rather than guessed."""
        if not self.available:
            return None
        usage: dict[str, Any] = {}
        if self.input_tokens is not None:
            usage["input_tokens"] = self.input_tokens
        if self.output_tokens is not None:
            usage["output_tokens"] = self.output_tokens
        if self.total_tokens is not None:
            usage["total_tokens"] = self.total_tokens
        elif self.input_tokens is not None and self.output_tokens is not None:
            usage["total_tokens"] = self.input_tokens + self.output_tokens
        details: dict[str, Any] = {}
        if self.cached_input_tokens is not None:
            details["cache_read"] = self.cached_input_tokens
        if details:
            usage["input_token_details"] = details
        if self.reasoning_tokens is not None:
            usage["output_token_details"] = {"reasoning": self.reasoning_tokens}
        return usage or None


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _details_int(details: Any, *keys: str) -> int | None:
    if details is None:
        return None
    getter = details.get if isinstance(details, dict) else lambda k, d=None: getattr(details, k, d)
    for key in keys:
        value = _int_or_none(getter(key))
        if value is not None:
            return value
    return None


def usage_from_openai(usage: Any, *, model_name: str | None = None, finish_reason: str | None = None) -> ProviderUsage:
    """Extract usage from an OpenAI SDK ``CompletionUsage`` object or mapping."""
    captured = ProviderUsage(model_name=model_name, finish_reason=finish_reason)
    if usage is None:
        return captured
    get = usage.get if isinstance(usage, dict) else lambda k, d=None: getattr(usage, k, d)
    captured.input_tokens = _int_or_none(get("prompt_tokens") if get("prompt_tokens") is not None else get("input_tokens"))
    captured.output_tokens = _int_or_none(
        get("completion_tokens") if get("completion_tokens") is not None else get("output_tokens")
    )
    captured.total_tokens = _int_or_none(get("total_tokens"))
    prompt_details = (
        get("prompt_tokens_details")
        or get("input_tokens_details")
        or get("input_token_details")
    )
    completion_details = (
        get("completion_tokens_details")
        or get("output_tokens_details")
        or get("output_token_details")
    )
    captured.cached_input_tokens = _details_int(prompt_details, "cached_tokens", "cache_read")
    captured.reasoning_tokens = _details_int(completion_details, "reasoning_tokens", "reasoning")
    return captured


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
        usage.cached_input_tokens = _details_int(details, "cache_read", "cached_tokens")
        output_details = get("output_token_details") or {}
        usage.reasoning_tokens = _details_int(output_details, "reasoning", "reasoning_tokens")
    response_meta = getattr(message, "response_metadata", None) or {}
    if isinstance(response_meta, dict):
        if not usage.available:
            token_usage = response_meta.get("token_usage") or response_meta.get("usage") or {}
            if token_usage:
                extracted = usage_from_openai(token_usage)
                usage.input_tokens = extracted.input_tokens
                usage.output_tokens = extracted.output_tokens
                usage.total_tokens = extracted.total_tokens
                usage.cached_input_tokens = extracted.cached_input_tokens
                usage.reasoning_tokens = extracted.reasoning_tokens
        usage.model_name = response_meta.get("model_name") or response_meta.get("model")
        usage.finish_reason = response_meta.get("finish_reason")
    openai_usage = getattr(message, "usage", None)
    if openai_usage is not None and not usage.available:
        extracted = usage_from_openai(
            openai_usage,
            model_name=getattr(message, "model", None),
        )
        extracted.finish_reason = usage.finish_reason
        return extracted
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
                    captured = usage_from_openai(token_usage, model_name=captured.model_name)
            if captured.model_name is None and isinstance(llm_output, dict):
                captured.model_name = llm_output.get("model_name")
            self.usage = captured
        except Exception:  # noqa: BLE001 - usage capture is best effort
            return
