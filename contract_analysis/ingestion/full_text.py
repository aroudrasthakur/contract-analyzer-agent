"""Full-document representation and model context-fit checks.

Page markers are presentation metadata for the reviewer. Original per-page
text remains the source of truth for evidence validation.
"""

from __future__ import annotations

from contract_analysis.core.interfaces import UnsupportedContractError
from contract_analysis.core.models import Document, ExtractionStatus

# Known provider context windows (input + output tokens). Prefix match uses
# the longest key so dated snapshots resolve to the same family.
_MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    "gpt-4.1": 1_047_576,
    "gpt-4.1-mini": 1_047_576,
    "gpt-4.1-nano": 1_047_576,
    "gpt-5.4": 400_000,
    "gpt-5.4-mini": 400_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4-turbo": 128_000,
    "gpt-4": 8_192,
    "gpt-3.5-turbo": 16_385,
    "o1": 200_000,
    "o1-mini": 128_000,
    "o3": 200_000,
    "o3-mini": 200_000,
    "o4-mini": 200_000,
}

# Conservative usable-context estimate when the exact remaining window cannot
# be known: reserve tokens for the system prompt, rulebook, tools, conversation
# history, and model output. Unknown models use a small default window.
_OUTPUT_RESERVE_TOKENS = 8_192
_PROMPT_OVERHEAD_TOKENS = 16_384
_UNKNOWN_MODEL_CONTEXT_WINDOW = 32_768
_MIN_USABLE_TOKENS = 2_048


def estimate_tokens_from_text(text: str) -> int:
    """Conservative token estimate that does not import runtime packages."""
    if not text:
        return 0
    try:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, (len(text) + 2) // 3)


def page_marker(page_number: int) -> str:
    return f"[PAGE {page_number}]"


def full_contract_text(document: Document) -> str:
    """Return the complete contract with explicit one-based page markers."""
    parts: list[str] = []
    for page in document.pages:
        status_note = ""
        if page.extraction_status != ExtractionStatus.COMPLETE:
            status_note = f"\n[EXTRACTION {page.extraction_status.value}]"
        body = page.text if page.text else ""
        parts.append(f"{page_marker(page.page_number)}{status_note}\n\n{body}")
    return "\n\n".join(parts)


def model_context_window(model: str) -> int:
    """Return the known context window, or a conservative default."""
    name = (model or "").strip().lower()
    if name in _MODEL_CONTEXT_WINDOWS:
        return _MODEL_CONTEXT_WINDOWS[name]
    candidates = [key for key in _MODEL_CONTEXT_WINDOWS if name.startswith(key + "-")]
    if candidates:
        return _MODEL_CONTEXT_WINDOWS[max(candidates, key=len)]
    return _UNKNOWN_MODEL_CONTEXT_WINDOW


def usable_context_tokens(model: str) -> int:
    """
    Conservative usable input budget for the marked contract text.

    Exact remaining context depends on prompts, tools, and output. This
    estimate subtracts documented reserves from the known window and never
    treats the raw window as fully available for contract text.
    """
    window = model_context_window(model)
    usable = window - _OUTPUT_RESERVE_TOKENS - _PROMPT_OVERHEAD_TOKENS
    return max(_MIN_USABLE_TOKENS, usable)


def require_full_context(document: Document, *, model: str) -> None:
    """Raise UnsupportedContractError instead of truncating or retrieving."""
    marked = full_contract_text(document)
    estimated = estimate_tokens_from_text(marked)
    usable = usable_context_tokens(model)
    if estimated > usable:
        raise UnsupportedContractError(
            f"Full contract text requires about {estimated} tokens, which exceeds "
            f"the conservative usable context of {usable} tokens for model {model!r}. "
            "The contract is not truncated."
        )


def extraction_coverage(document: Document) -> dict[str, object]:
    """Structured extraction coverage for absence-claim evaluation."""
    unreadable = [
        page.page_number
        for page in document.pages
        if page.extraction_status == ExtractionStatus.UNREADABLE
    ]
    partial = [
        page.page_number
        for page in document.pages
        if page.extraction_status == ExtractionStatus.PARTIAL
    ]
    complete = [
        page.page_number
        for page in document.pages
        if page.extraction_status == ExtractionStatus.COMPLETE
    ]
    incomplete = bool(unreadable or partial)
    return {
        "page_count": document.page_count,
        "complete_pages": complete,
        "partial_pages": partial,
        "unreadable_pages": unreadable,
        "absence_claim_definitive": not incomplete,
        "scope": (
            "supplied_document_incomplete_extraction"
            if incomplete
            else "supplied_document"
        ),
    }


def absence_claim_is_definitive(document: Document) -> bool:
    """Absence claims are definitive only when every page extracted completely."""
    return bool(extraction_coverage(document)["absence_claim_definitive"])
