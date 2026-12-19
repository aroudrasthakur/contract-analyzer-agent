"""OpenAI review-model accounting tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from contract_analysis.core.models import ConversationMessage
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.llm_gateway import OpenAIReviewModel


@pytest.mark.asyncio
async def test_openai_review_model_uses_configured_model_and_records_tokens(settings) -> None:
    class _Client:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=self)
            self.models: list[str] = []

        async def create(self, **kwargs):
            self.models.append(kwargs["model"])
            usage = SimpleNamespace(
                prompt_tokens=9,
                completion_tokens=3,
                total_tokens=12,
                prompt_tokens_details=SimpleNamespace(cached_tokens=1),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
            )
            message = SimpleNamespace(content='{"findings":[]}', tool_calls=[])
            choice = SimpleNamespace(message=message, finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=usage, model=kwargs["model"])

    logger = JsonlEventLogger(
        settings.contract_analysis_log_path,
        analysis_id="analysis-test",
        thread_id="analysis-test",
    )
    client = _Client()
    model = OpenAIReviewModel(settings, logger=logger, client=client)
    turn = await model.complete(
        [ConversationMessage(role="user", content="hello")],
        model=settings.contract_analysis_model,
    )
    assert client.models == [settings.contract_analysis_model]
    assert turn.message.role == "assistant"
    snap = model.collector.snapshot
    assert snap.llm_requests == 1
    assert snap.input_tokens == 9
    assert snap.output_tokens == 3
    assert snap.cached_input_tokens == 1
