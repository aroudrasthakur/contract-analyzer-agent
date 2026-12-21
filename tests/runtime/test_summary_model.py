"""Mocked OpenAI summary-model accounting."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from contract_analysis.reporting.llm_summary import SUMMARY_SYSTEM_PROMPT
from contract_analysis.runtime.summary_model import OpenAISummaryModel


@pytest.mark.asyncio
async def test_openai_summary_model_uses_configured_model_without_tools(settings) -> None:
    class _Client:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            usage = SimpleNamespace(
                prompt_tokens=11,
                completion_tokens=5,
                total_tokens=16,
                prompt_tokens_details=SimpleNamespace(cached_tokens=0),
                completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
            )
            message = SimpleNamespace(content="Readable executive summary.")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message, finish_reason="stop")],
                usage=usage,
                model=kwargs["model"],
            )

    client = _Client()
    model = OpenAISummaryModel(settings, client=client)
    text = await model.complete(
        system_prompt=SUMMARY_SYSTEM_PROMPT,
        user_payload='{"findings":[]}',
    )
    assert text == "Readable executive summary."
    assert client.calls[0]["model"] == settings.contract_analysis_summary_model
    assert client.calls[0]["model"] != settings.contract_analysis_model
    assert "tools" not in client.calls[0]
    assert "response_format" not in client.calls[0]
    assert model._collector.snapshot.llm_requests == 1
    assert model._collector.snapshot.review_agent_iterations == 0
    assert model._collector.snapshot.input_tokens == 11
    assert model._collector.snapshot.output_tokens == 5
