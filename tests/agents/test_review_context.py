"""Conversation assembly for validation feedback."""

from __future__ import annotations

from contract_analysis.agents.review_context import (
    FEEDBACK_HEADER,
    append_pending_context,
)
from contract_analysis.core.models import ConversationMessage, Document, ExtractionStatus, Page
from contract_analysis.core.state import initial_review_state


def _state(feedback: str):
    document = Document(
        document_id="ab" * 32,
        filename="inline.pdf",
        page_count=1,
        pages=[Page(page_number=1, text="Services Agreement", extraction_status=ExtractionStatus.COMPLETE)],
    )
    state = initial_review_state(document, analysis_id="feedback-test")
    state["validation_feedback"] = feedback
    return state


def test_shorter_remaining_feedback_is_appended_when_it_is_a_prefix_of_older_feedback() -> None:
    older = (
        f"{FEEDBACK_HEADER}\n"
        "- issue_id=issue_f3 type=UNSUPPORTED_CONCLUSION finding_id=F-3\n"
        "- issue_id=issue_cite type=INVALID_CITATION\n\n"
        "Correct the specific affected finding or rule applicability row, "
        "or retrieve the necessary source text. Do not alter unaffected findings unnecessarily."
    )
    current = (
        f"{FEEDBACK_HEADER}\n"
        "- issue_id=issue_f3 type=UNSUPPORTED_CONCLUSION finding_id=F-3"
    )
    messages = [
        ConversationMessage(role="system", content="review"),
        ConversationMessage(role="user", content=older),
        ConversationMessage(role="assistant", content="{}"),
    ]
    updated = append_pending_context(messages, _state(current))
    assert updated[-1].role == "user"
    assert updated[-1].content.startswith(current)
    assert "issue_cite" not in updated[-1].content
    assert updated[-1].content != older


def test_identical_latest_feedback_is_not_appended_again() -> None:
    current = f"{FEEDBACK_HEADER}\n- issue_id=issue_f3 type=AMBIGUITY finding_id=F-3"
    first = append_pending_context(
        [ConversationMessage(role="assistant", content="{}")],
        _state(current),
    )
    second = append_pending_context(first, _state(current))
    feedback_messages = [
        message
        for message in second
        if message.role == "user" and (message.content or "").startswith(FEEDBACK_HEADER)
    ]
    assert len(feedback_messages) == 1
