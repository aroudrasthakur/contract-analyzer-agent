"""Conservative token estimation for local accounting.

These estimates are never substituted for missing provider usage. When the
provider does not report tokens, metrics record ``null``.
"""

from __future__ import annotations

from typing import Any


def estimate_tokens_from_text(text: str) -> int:
    """Return a conservative token estimate for arbitrary text."""
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, (len(text) + 2) // 3)


def estimate_tokens_from_messages(messages: Any) -> int:
    """Estimate input tokens for LangChain-style or OpenAI-style message sequences."""
    total = 0
    if messages is None:
        return 0
    for message in messages:
        content = getattr(message, "content", None)
        if content is None and isinstance(message, dict):
            content = message.get("content", message)
        elif content is None:
            content = message
        if isinstance(content, str):
            total += estimate_tokens_from_text(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    total += estimate_tokens_from_text(str(part["text"]))
                else:
                    total += estimate_tokens_from_text(str(part))
        else:
            total += estimate_tokens_from_text(str(content) if content is not None else "")
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls is None and isinstance(message, dict):
            tool_calls = message.get("tool_calls")
        if tool_calls:
            total += estimate_tokens_from_text(str(tool_calls))
    return max(total, 1)
