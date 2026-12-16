from __future__ import annotations

import pytest

from contract_analysis.core.config import (
    ConfigurationError,
    ExecutionLimits,
    Settings,
    execution_limits_from_env,
    load_env_files,
)


def test_settings_defaults_from_env(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.delenv("CONTRACT_ANALYSIS_MODEL", raising=False)
    settings = Settings.from_env()
    assert settings.contract_analysis_model == "gpt-4.1-mini"
    assert settings.contract_analysis_embedding_model == "text-embedding-3-small"
    assert settings.openai_api_key.get_secret_value() == "sk-test-key"


def test_settings_missing_api_key(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigurationError):
        Settings.from_env(environ={})


def test_settings_redacted_dump(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    settings = Settings.from_env()
    dumped = settings.model_dump_redacted()
    assert dumped["openai_api_key"] == "***"
    assert "sk-secret" not in repr(settings)
    assert "sk-secret" not in settings.model_dump_json()


def test_settings_path_override(tmp_path, monkeypatch) -> None:
    db = tmp_path / "chk" / "state.sqlite"
    log = tmp_path / "logs" / "trace.jsonl"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("CONTRACT_ANALYSIS_DB_PATH", str(db))
    monkeypatch.setenv("CONTRACT_ANALYSIS_LOG_PATH", str(log))
    settings = Settings.from_env()
    settings.ensure_runtime_dirs()
    assert db.parent.exists()
    assert log.parent.exists()


def test_settings_load_dotenv_file(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text(
        "OPENAI_API_KEY=sk-from-dotenv\nCONTRACT_ANALYSIS_MODEL=gpt-4.1-mini\n"
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    loaded = load_env_files()
    assert loaded is not None
    settings = Settings.from_env()
    assert settings.openai_api_key.get_secret_value() == "sk-from-dotenv"


def test_dotenv_does_not_override_shell(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-from-dotenv\n")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-shell")
    load_env_files()
    settings = Settings.from_env()
    assert settings.openai_api_key.get_secret_value() == "sk-from-shell"


def test_execution_limits_reject_non_positive() -> None:
    with pytest.raises(Exception):
        ExecutionLimits(max_llm_calls=0)


def test_execution_limits_unlimited_from_env(monkeypatch) -> None:
    import os

    monkeypatch.setenv("CONTRACT_ANALYSIS_UNLIMITED_EXECUTION", "true")
    limits = execution_limits_from_env(os.environ)
    assert limits.unlimited_execution is True
    assert limits.llm_request_timeout_seconds >= 86_400.0


def test_execution_limits_guardrails_when_unlimited_disabled(monkeypatch) -> None:
    import os

    monkeypatch.setenv("CONTRACT_ANALYSIS_UNLIMITED_EXECUTION", "false")
    monkeypatch.setenv("CONTRACT_ANALYSIS_MAX_TOTAL_TOKENS", "200000")
    limits = execution_limits_from_env(os.environ)
    assert limits.unlimited_execution is False
    assert limits.max_total_tokens == 200_000


def test_execution_limits_from_env_overrides(monkeypatch) -> None:
    import os

    monkeypatch.setenv("CONTRACT_ANALYSIS_UNLIMITED_EXECUTION", "false")
    monkeypatch.setenv("CONTRACT_ANALYSIS_LLM_REQUEST_TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("CONTRACT_ANALYSIS_OPERATION_TIMEOUT_CAP_SECONDS", "75")
    limits = execution_limits_from_env(os.environ)
    assert limits.llm_request_timeout_seconds == 90.0
    assert limits.operation_timeout_cap_seconds == 75.0