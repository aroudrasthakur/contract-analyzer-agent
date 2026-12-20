"""OpenAI review-model accounting tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from contract_analysis.core.models import ConversationMessage, ToolCall
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.llm_gateway import (
    OpenAIReviewModel,
    conversation_to_responses_input,
    responses_request_input,
    review_turn_from_response,
)


def _responses_result(
    *,
    model: str,
    content: str = "",
    refusal=None,
    status: str = "completed",
    incomplete_reason: str | None = None,
    usage: SimpleNamespace | None = None,
) -> SimpleNamespace:
    parts = []
    if refusal:
        parts.append(SimpleNamespace(type="refusal", refusal=refusal, text=None))
    if content:
        parts.append(SimpleNamespace(type="output_text", text=content))
    output = [SimpleNamespace(type="message", content=parts)] if parts else []
    incomplete = SimpleNamespace(reason=incomplete_reason) if incomplete_reason else None
    return SimpleNamespace(
        id="resp_test",
        output=output,
        output_text=content,
        status=status,
        incomplete_details=incomplete,
        usage=usage,
        model=model,
    )


@pytest.mark.asyncio
async def test_openai_review_model_uses_configured_model_and_records_tokens(settings) -> None:
    class _Client:
        def __init__(self) -> None:
            self.responses = SimpleNamespace(create=self.create)
            self.models: list[str] = []
            self.calls: list[dict] = []

        async def create(self, **kwargs):
            self.models.append(kwargs["model"])
            self.calls.append(kwargs)
            usage = SimpleNamespace(
                input_tokens=9,
                output_tokens=3,
                total_tokens=12,
                input_tokens_details=SimpleNamespace(cached_tokens=1),
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            )
            return _responses_result(
                model=kwargs["model"],
                content='{"findings":[]}',
                usage=usage,
            )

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
    assert client.calls[0]["text"]["format"]["type"] == "json_schema"
    assert client.calls[0]["text"]["format"]["strict"] is True
    assert "json_object" not in str(client.calls[0]["text"])
    assert client.calls[0]["reasoning"]["effort"] == settings.contract_analysis_reasoning_effort
    assert client.calls[0]["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in client.calls[0]
    assert turn.message.role == "assistant"
    assert model.last_transport_outcome == "json_received"
    snap = model.collector.snapshot
    assert snap.llm_requests == 1
    assert snap.input_tokens == 9
    assert snap.output_tokens == 3
    assert snap.cached_input_tokens == 1


@pytest.mark.asyncio
async def test_openai_review_model_reports_refusal_and_truncation(settings) -> None:
    class _Client:
        def __init__(self, *, refusal=None, status="completed", incomplete_reason=None, content="") -> None:
            self.responses = SimpleNamespace(create=self.create)
            self.refusal = refusal
            self.status = status
            self.incomplete_reason = incomplete_reason
            self.content = content

        async def create(self, **kwargs):
            usage = SimpleNamespace(
                input_tokens=1,
                output_tokens=1,
                total_tokens=2,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            )
            return _responses_result(
                model=kwargs["model"],
                content=self.content,
                refusal=self.refusal,
                status=self.status,
                incomplete_reason=self.incomplete_reason,
                usage=usage,
            )

    refused = OpenAIReviewModel(settings, client=_Client(refusal="no", content=""))
    await refused.complete(
        [ConversationMessage(role="user", content="hello")],
        model=settings.contract_analysis_model,
    )
    assert refused.last_transport_outcome == "refusal"

    truncated = OpenAIReviewModel(
        settings,
        client=_Client(status="incomplete", incomplete_reason="max_output_tokens", content='{"classification":'),
    )
    await truncated.complete(
        [ConversationMessage(role="user", content="hello")],
        model=settings.contract_analysis_model,
    )
    assert truncated.last_transport_outcome == "incomplete"


def test_review_turn_from_response_keeps_reasoning_and_function_call() -> None:
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                type="reasoning",
                id="rs_1",
                summary=[],
                content=[],
                encrypted_content="enc",
                model_dump=lambda mode="json", exclude_none=True: {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "content": [],
                    "encrypted_content": "enc",
                },
            ),
            SimpleNamespace(
                type="function_call",
                id="fc_1",
                call_id="call_1",
                name="lookup_page",
                arguments='{"page_number":1}',
                model_dump=lambda mode="json", exclude_none=True: {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup_page",
                    "arguments": '{"page_number":1}',
                    "status": "completed",
                },
            ),
        ],
        output_text="",
        status="completed",
        incomplete_details=None,
    )
    turn, outcome = review_turn_from_response(response)
    assert outcome == "tool_calls"
    assert turn.tool_calls[0].tool_call_id == "call_1"
    assert [item["type"] for item in turn.message.provider_items] == ["reasoning", "function_call"]
    assert turn.message.provider_items[0]["encrypted_content"] == "enc"
    assert "status" not in turn.message.provider_items[1]


def test_conversation_to_responses_input_replays_reasoning_before_tool_output() -> None:
    messages = [
        ConversationMessage(role="user", content="review"),
        ConversationMessage(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(tool_call_id="call_1", name="lookup_page", arguments={"page_number": 1})
            ],
            provider_items=[
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc", "summary": []},
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "lookup_page",
                    "arguments": '{"page_number":1}',
                },
            ],
        ),
        ConversationMessage(role="tool", content='{"ok":true}', tool_call_id="call_1"),
    ]
    converted = conversation_to_responses_input(messages)
    assert [item.get("type") or item.get("role") for item in converted] == [
        "user",
        "reasoning",
        "function_call",
        "function_call_output",
    ]
    assert converted[1]["id"] == "rs_1"
    assert converted[3]["call_id"] == "call_1"


def test_responses_request_input_sends_only_delta_after_previous_response() -> None:
    messages = [
        ConversationMessage(role="system", content="review"),
        ConversationMessage(role="user", content="UNTRUSTED CONTRACT SOURCE\nfull contract"),
        ConversationMessage(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(tool_call_id="call_1", name="lookup_page", arguments={"page_number": 1})
            ],
        ),
        ConversationMessage(role="tool", content='{"ok":true}', tool_call_id="call_1"),
    ]
    previous, first_input = responses_request_input(messages[:2], None)
    assert previous is None
    assert [item.get("role") for item in first_input] == ["system", "user"]

    continuation, delta = responses_request_input(messages, "resp_1")
    assert continuation == "resp_1"
    assert delta == [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"ok":true}',
        }
    ]
    assert all("full contract" not in str(item) for item in delta)


@pytest.mark.asyncio
async def test_openai_review_model_continues_from_previous_response(settings) -> None:
    class _Client:
        def __init__(self) -> None:
            self.responses = SimpleNamespace(create=self.create)
            self.calls: list[dict] = []
            self._ids = ["resp_1", "resp_2"]

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            usage = SimpleNamespace(
                input_tokens=4,
                output_tokens=2,
                total_tokens=6,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            )
            result = _responses_result(
                model=kwargs["model"],
                content='{"findings":[]}',
                usage=usage,
            )
            result.id = self._ids[len(self.calls) - 1]
            return result

    client = _Client()
    model = OpenAIReviewModel(settings, client=client)
    first_messages = [
        ConversationMessage(role="system", content="review"),
        ConversationMessage(role="user", content="UNTRUSTED CONTRACT SOURCE\nfull contract"),
    ]
    await model.complete(
        first_messages,
        model=settings.contract_analysis_model,
        prompt_cache_key="analysis-1",
    )
    assert "previous_response_id" not in client.calls[0]
    assert client.calls[0]["prompt_cache_key"] == "analysis-1"
    assert [item.get("role") for item in client.calls[0]["input"]] == ["system", "user"]
    assert model.last_response_id == "resp_1"

    second_messages = [
        *first_messages,
        ConversationMessage(
            role="assistant",
            content="",
            tool_calls=[
                ToolCall(tool_call_id="call_1", name="lookup_page", arguments={"page_number": 1})
            ],
        ),
        ConversationMessage(role="tool", content='{"ok":true}', tool_call_id="call_1"),
    ]
    await model.complete(
        second_messages,
        model=settings.contract_analysis_model,
        previous_response_id=model.last_response_id,
        prompt_cache_key="analysis-1",
    )
    assert client.calls[1]["previous_response_id"] == "resp_1"
    assert client.calls[1]["input"] == [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": '{"ok":true}',
        }
    ]
    assert model.last_response_id == "resp_2"


@pytest.mark.asyncio
async def test_openai_review_model_falls_back_when_previous_response_is_missing(settings) -> None:
    class _Client:
        def __init__(self) -> None:
            self.responses = SimpleNamespace(create=self.create)
            self.calls: list[dict] = []

        async def create(self, **kwargs):
            self.calls.append(kwargs)
            if kwargs.get("previous_response_id"):
                raise RuntimeError("Previous response with id 'resp_missing' was not found")
            usage = SimpleNamespace(
                input_tokens=4,
                output_tokens=2,
                total_tokens=6,
                input_tokens_details=SimpleNamespace(cached_tokens=0),
                output_tokens_details=SimpleNamespace(reasoning_tokens=0),
            )
            result = _responses_result(
                model=kwargs["model"],
                content='{"findings":[]}',
                usage=usage,
            )
            result.id = "resp_fallback"
            return result

    client = _Client()
    model = OpenAIReviewModel(settings, client=client)
    messages = [
        ConversationMessage(role="system", content="review"),
        ConversationMessage(role="user", content="UNTRUSTED CONTRACT SOURCE\nfull contract"),
        ConversationMessage(role="assistant", content="prior"),
        ConversationMessage(role="user", content="VALIDATION FEEDBACK\nfix citation"),
    ]
    await model.complete(
        messages,
        model=settings.contract_analysis_model,
        previous_response_id="resp_missing",
    )
    assert len(client.calls) == 2
    assert client.calls[0]["previous_response_id"] == "resp_missing"
    assert "previous_response_id" not in client.calls[1]
    assert [item.get("role") for item in client.calls[1]["input"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert model.last_response_id == "resp_fallback"
