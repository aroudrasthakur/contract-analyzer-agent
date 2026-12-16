from __future__ import annotations

import pytest

from contract_analysis.core.config import ConfigurationError, ExecutionLimits, Settings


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


def test_execution_limits_reject_non_positive() -> None:
    with pytest.raises(Exception):
        ExecutionLimits(max_llm_calls=0)