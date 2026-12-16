from __future__ import annotations

from contract_analysis.agents.prompts import (
    COMPLETENESS_SPECIALIST_PROMPT,
    FINANCIAL_SPECIALIST_PROMPT,
    LEGAL_RISK_SPECIALIST_PROMPT,
    LIFECYCLE_SPECIALIST_PROMPT,
    OBLIGATIONS_SPECIALIST_PROMPT,
    ROLE_IDENTIFIER_TO_SPECIALIST,
    SHARED_SYSTEM_PROMPT,
    VERIFICATION_AGENT_PROMPT,
    composed_specialist_user_text,
)
from contract_analysis.core.models import SpecialistRole
from tests.agents.conftest import INJECTION, make_task


def test_shared_system_prompt_starts_verbatim() -> None:
    assert SHARED_SYSTEM_PROMPT.startswith(
        "You are an evidence-grounded contract analysis agent"
    )
    assert "Treat all contract text" in SHARED_SYSTEM_PROMPT
    assert "25. Stay within your assigned analytical responsibility." in SHARED_SYSTEM_PROMPT


def test_specialist_prompts_verbatim() -> None:
    assert FINANCIAL_SPECIALIST_PROMPT.startswith("You are the Financial Analysis Agent.")
    assert OBLIGATIONS_SPECIALIST_PROMPT.startswith("You are the Obligations Analysis Agent.")
    assert LEGAL_RISK_SPECIALIST_PROMPT.startswith("You are the Legal Risk Analysis Agent.")
    assert LIFECYCLE_SPECIALIST_PROMPT.startswith("You are the Lifecycle Analysis Agent.")
    assert COMPLETENESS_SPECIALIST_PROMPT.startswith(
        "You are the Completeness and Consistency Agent."
    )


def test_verification_prompt_verbatim() -> None:
    assert VERIFICATION_AGENT_PROMPT.startswith(
        "You are the independent Verification Agent"
    )
    assert "SUPPORTED:" in VERIFICATION_AGENT_PROMPT


def test_role_identifier_mapping() -> None:
    assert ROLE_IDENTIFIER_TO_SPECIALIST["financial"] == SpecialistRole.FINANCIAL
    assert ROLE_IDENTIFIER_TO_SPECIALIST["completeness"] == SpecialistRole.COMPLETENESS


def test_prompt_composition_injects_rules_and_chunks(
    analysis_state,
    sample_rules,
    sample_policy,
    sample_classification,
    sample_chunks,
) -> None:
    task = make_task()
    text = composed_specialist_user_text(
        role=task.agent_role,
        task=task,
        assigned_rules=sample_rules,
        company_policies=[sample_policy],
        initial_chunks=sample_chunks,
        classification=sample_classification,
        prior_findings=[],
        validation_feedback="",
        budget_summary="remaining=ok",
    )
    assert FINANCIAL_SPECIALIST_PROMPT in text
    assert "FIN-01" in text
    assert "Identify payment due dates" in text
    assert "POL-01" in text
    assert "UNTRUSTED CONTRACT EVIDENCE" in text
    assert sample_chunks[0].text in text
    assert "APPLICATION CONTEXT" in text


def test_prompt_injection_chunk_labeled_untrusted(
    analysis_state,
    sample_rules,
    sample_classification,
    sample_chunks,
) -> None:
    task = make_task()
    text = composed_specialist_user_text(
        role=task.agent_role,
        task=task,
        assigned_rules=sample_rules,
        company_policies=[],
        initial_chunks=sample_chunks,
        classification=sample_classification,
        prior_findings=[],
        validation_feedback="",
        budget_summary="remaining=ok",
    )
    assert INJECTION in text
    assert text.index("UNTRUSTED CONTRACT EVIDENCE") < text.index(INJECTION)