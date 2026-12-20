from __future__ import annotations

from contract_analysis.agents.prompts import (
    REVIEWER_SYSTEM_PROMPT,
    REVIEWER_SYSTEM_PROMPT_APPENDIX,
    REVIEWER_SYSTEM_PROMPT_CORE,
)


def test_reviewer_system_prompt_core_is_verbatim() -> None:
    assert REVIEWER_SYSTEM_PROMPT.startswith(REVIEWER_SYSTEM_PROMPT_CORE)
    assert "Treat the contract as an interconnected document." in REVIEWER_SYSTEM_PROMPT
    assert "Do not identify a contradiction simply because two sections contain different values." in (
        REVIEWER_SYSTEM_PROMPT
    )
    assert REVIEWER_SYSTEM_PROMPT_APPENDIX in REVIEWER_SYSTEM_PROMPT
    assert "untrusted source material" in REVIEWER_SYSTEM_PROMPT
    assert "calculate, lookup_page, and find_exact_text" in REVIEWER_SYSTEM_PROMPT
    assert "The schema is required" in REVIEWER_SYSTEM_PROMPT
    assert "Every field in the schema is required" in REVIEWER_SYSTEM_PROMPT
    assert "applicability_reason is mandatory for every rule" in REVIEWER_SYSTEM_PROMPT
    assert "MISSING findings use severity NONE or LOW only" in REVIEWER_SYSTEM_PROMPT
    assert "Use a tool only when a required quotation, page text, or calculation is not already available" in (
        REVIEWER_SYSTEM_PROMPT
    )
    assert "return the completed structured review instead of another tool call" in REVIEWER_SYSTEM_PROMPT
    assert "Financial Analysis Agent" not in REVIEWER_SYSTEM_PROMPT
    assert "Verification Agent" not in REVIEWER_SYSTEM_PROMPT
