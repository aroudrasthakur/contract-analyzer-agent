"""Top-level pytest configuration."""

import pytest

pytest_plugins = ["tests.core.conftest"]


@pytest.fixture(autouse=True)
def _no_live_langsmith(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests never export to LangSmith, even if the developer shell enables it."""
    for name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2", "LANGCHAIN_TRACING"):
        monkeypatch.setenv(name, "false")
    for name in ("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"):
        monkeypatch.delenv(name, raising=False)
