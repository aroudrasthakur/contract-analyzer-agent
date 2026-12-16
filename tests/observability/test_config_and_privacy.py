"""Configuration resolution, tracer fallback, sanitization, and secret handling."""

from __future__ import annotations

from contract_analysis.observability import (
    ObservabilitySettings,
    TracingStatus,
    create_tracer,
    make_anonymizer,
    redact_secrets,
    sanitize_payload,
    tracing_notices,
)
from contract_analysis.observability.client import build_langsmith_client
from tests.observability.conftest import FakeLangSmithClient, obs_settings

FAKE_OPENAI_KEY = "sk-" + "test" * 6
FAKE_LANGSMITH_KEY = "lsv2_pt_" + "a" * 16


def _env(**overrides: str) -> dict[str, str]:
    env = {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": FAKE_LANGSMITH_KEY}
    env.update(overrides)
    return env


def test_tracing_is_off_unless_requested() -> None:
    assert ObservabilitySettings.from_env({}).status() == TracingStatus.DISABLED_BY_CONFIG
    assert (
        ObservabilitySettings.from_env({"LANGSMITH_TRACING": "false"}).status()
        == TracingStatus.DISABLED_BY_CONFIG
    )
    settings = ObservabilitySettings.from_env({})
    assert settings.project == "contract-analysis"
    assert settings.endpoint == "https://api.smith.langchain.com"
    assert settings.trace_content is False
    tracer = create_tracer(settings, client=FakeLangSmithClient())
    assert not tracer.enabled


def test_enabled_configuration() -> None:
    settings = ObservabilitySettings.from_env(_env(LANGSMITH_PROJECT="my-project"))
    assert settings.status() == TracingStatus.ENABLED
    assert settings.project == "my-project"
    assert settings.content_mode == "metadata"


def test_missing_or_invalid_credentials_disable_tracing() -> None:
    assert ObservabilitySettings.from_env(_env(LANGSMITH_API_KEY="")).status() == (
        TracingStatus.MISSING_API_KEY
    )
    assert ObservabilitySettings.from_env(_env(LANGSMITH_API_KEY="short")).status() == (
        TracingStatus.INVALID_API_KEY
    )
    assert ObservabilitySettings.from_env(_env(LANGSMITH_ENDPOINT="not a url")).status() == (
        TracingStatus.INVALID_ENDPOINT
    )
    for env in (
        _env(LANGSMITH_API_KEY=""),
        _env(LANGSMITH_API_KEY="short"),
        _env(LANGSMITH_ENDPOINT="ftp://example"),
    ):
        tracer = create_tracer(ObservabilitySettings.from_env(env), client=FakeLangSmithClient())
        assert not tracer.enabled
        notices = tracing_notices(tracer)
        assert notices and "disabled" in notices[0]
        assert FAKE_LANGSMITH_KEY not in " ".join(notices)


def test_client_initialization_failure_falls_back_to_local_tracing() -> None:
    def broken_factory(*_args, **_kwargs):
        raise RuntimeError("cannot construct client")

    tracer = create_tracer(ObservabilitySettings.from_env(_env()), client_factory=broken_factory)
    assert not tracer.enabled
    assert tracer.status == TracingStatus.CLIENT_INIT_FAILED
    with tracer.analysis_root():
        pass
    tracer.flush()


def test_full_content_mode_emits_stderr_warning() -> None:
    tracer = create_tracer(obs_settings(content=True), client=FakeLangSmithClient())
    notices = tracing_notices(tracer)
    assert any(n.startswith("WARNING") and "CONTRACT_ANALYSIS_TRACE_CONTENT" in n for n in notices)
    metadata_only = create_tracer(obs_settings(), client=FakeLangSmithClient())
    assert not any(n.startswith("WARNING") for n in tracing_notices(metadata_only))


def test_redacted_settings_never_expose_key() -> None:
    settings = ObservabilitySettings.from_env(_env())
    dumped = str(settings.redacted())
    assert FAKE_LANGSMITH_KEY not in dumped


def test_secret_values_and_keys_are_scrubbed_in_both_modes() -> None:
    payload = {
        "openai_api_key": FAKE_OPENAI_KEY,
        "note": f"Authorization: Bearer abc.def.ghi and {FAKE_OPENAI_KEY}",
        "langsmith": FAKE_LANGSMITH_KEY,
        "api_key=value": 1,
        "config": "api_key=supersecret123",
        "next_page_token": "abc",
        "total_tokens": 42,
    }
    for content_mode in (False, True):
        clean = sanitize_payload(payload, content_mode=content_mode)
        text = str(clean)
        assert FAKE_OPENAI_KEY not in text
        assert FAKE_LANGSMITH_KEY not in text
        assert "supersecret123" not in text
        assert "abc.def.ghi" not in text
        assert clean["openai_api_key"] == "[REDACTED]"
        assert clean["next_page_token"] == "[REDACTED]"
        assert clean["total_tokens"] == 42


def test_metadata_mode_blocks_content_keys_and_long_text() -> None:
    long_text = "x" * 400
    payload = {
        "query": "payment terms Zephyrine",
        "messages": [{"role": "user", "content": "contract text"}],
        "exact_quote": "thirty (30) days",
        "amount": "$1,000.00",
        "affected_parties": ["Zephyrine"],
        "reviewer": "Jane Reviewer",
        "justification": "Because the clause says so",
        "nested": {"documents": [{"page_content": "clause"}]},
        "free_text": long_text,
        "chunk_ids": ["c1", "c2"],
        "returned_count": 2,
    }
    clean = sanitize_payload(payload, content_mode=False)
    assert clean["query"] == "[redacted:metadata-only]"
    assert clean["messages"] == "[redacted:metadata-only]"
    assert clean["exact_quote"] == "[redacted:metadata-only]"
    assert clean["amount"] == "[redacted:metadata-only]"
    assert clean["affected_parties"] == "[redacted:metadata-only]"
    assert clean["reviewer"] == "[redacted:metadata-only]"
    assert clean["justification"] == "[redacted:metadata-only]"
    assert clean["nested"]["documents"] == "[redacted:metadata-only]"
    assert clean["free_text"] == "[redacted len=400]"
    assert clean["chunk_ids"] == ["c1", "c2"]
    assert clean["returned_count"] == 2


def test_content_mode_keeps_content_but_truncates() -> None:
    clean = sanitize_payload(
        {"query": "payment terms", "free_text": "y" * 25_000}, content_mode=True
    )
    assert clean["query"] == "payment terms"
    assert clean["free_text"].startswith("y" * 100)
    assert "truncated" in clean["free_text"]


def test_redact_secrets_leaves_ordinary_text_alone() -> None:
    assert redact_secrets("Payment due within 30 days.") == "Payment due within 30 days."


def test_real_client_anonymizer_applies_to_inputs_outputs_and_errors() -> None:
    """A real langsmith Client (no requests issued) hides content before upload."""
    settings = obs_settings()
    client = build_langsmith_client(settings)
    try:
        hidden_inputs = client._hide_run_inputs(
            {"query": "payment", "task_id": "t1", "api_key": FAKE_OPENAI_KEY}
        )
        assert hidden_inputs == {
            "query": "[redacted:metadata-only]",
            "task_id": "t1",
            "api_key": "[REDACTED]",
        }
        hidden_outputs = client._hide_run_outputs({"response": "contract text", "count": 1})
        assert hidden_outputs["response"] == "[redacted:metadata-only]"
        assert FAKE_OPENAI_KEY not in client._hide_run_error(f"boom {FAKE_OPENAI_KEY}")
        full = build_langsmith_client(obs_settings(content=True))
        try:
            assert full._hide_run_inputs({"query": "payment"}) == {"query": "payment"}
        finally:
            full.close()
    finally:
        client.close()
    assert make_anonymizer(content_mode=False)({"query": "q"}) == {
        "query": "[redacted:metadata-only]"
    }
