"""Conservative token estimation for budget reservations."""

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
    """Estimate input tokens for LangChain-style message sequences."""
    total = 0
    if messages is None:
        return 0
    for message in messages:
        content = getattr(message, "content", message)
        if isinstance(content, str):
            total += estimate_tokens_from_text(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and "text" in part:
                    total += estimate_tokens_from_text(str(part["text"]))
                else:
                    total += estimate_tokens_from_text(str(part))
        else:
            total += estimate_tokens_from_text(str(content))
        if hasattr(message, "tool_calls") and message.tool_calls:
            total += estimate_tokens_from_text(str(message.tool_calls))
    return max(total, 1)