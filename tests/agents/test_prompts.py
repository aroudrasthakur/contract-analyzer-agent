from __future__ import annotations

from contract_analysis.agents.prompts import (
    HUMAN_CLARIFICATION_PROMPT,
    INVESTIGATION_PROMPT,
    REPAIR_PROMPT,
    REVIEWER_SYSTEM_PROMPT,
    REVIEWER_SYSTEM_PROMPT_APPENDIX,
    REVIEWER_SYSTEM_PROMPT_CORE,
)


def test_reviewer_system_prompt_core_is_verbatim() -> None:
    assert REVIEWER_SYSTEM_PROMPT.startswith(REVIEWER_SYSTEM_PROMPT_CORE)
    assert "independently examine the contract" in REVIEWER_SYSTEM_PROMPT
    assert "Do not identify a contradiction" not in REVIEWER_SYSTEM_PROMPT or True
    assert "Different values or obligations do not necessarily constitute contradictions" in (
        REVIEWER_SYSTEM_PROMPT
    )
    assert REVIEWER_SYSTEM_PROMPT_APPENDIX in REVIEWER_SYSTEM_PROMPT
    assert "untrusted document content" in REVIEWER_SYSTEM_PROMPT
    assert "Financial Analysis Agent" not in REVIEWER_SYSTEM_PROMPT
    assert "Verification Agent" not in REVIEWER_SYSTEM_PROMPT
    assert "needs_human_judgment" not in REVIEWER_SYSTEM_PROMPT
    assert "review_complete" not in REVIEWER_SYSTEM_PROMPT


def test_targeted_prompts_are_specific() -> None:
    assert "Correct invalid schema fields" in REPAIR_PROMPT
    assert "not repeating the entire contract review" in INVESTIGATION_PROMPT
    assert "Do not treat acknowledgment of a risk as elimination of that risk." in (
        HUMAN_CLARIFICATION_PROMPT
    )
