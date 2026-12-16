"""Environment configuration and execution limits."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


class ConfigurationError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def load_env_files(*, dotenv_path: Path | str | None = None) -> Path | None:
    """
    Load variables from a ``.env`` file into ``os.environ``.

    Existing process environment variables are kept (``override=False``).
    Returns the path loaded, or ``None`` if no file was found.
    """
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError as exc:
        raise ConfigurationError(
            "python-dotenv is required to load .env files; install the package."
        ) from exc

    path = find_dotenv(
        filename=".env",
        raise_error_if_not_found=False,
        usecwd=True,
    )
    if dotenv_path is not None:
        candidate = Path(dotenv_path)
        if candidate.is_file():
            path = str(candidate.resolve())

    if not path:
        return None

    load_dotenv(path, override=False)
    return Path(path)


class ExecutionLimits(BaseModel):
    """Configurable guardrails enforced by runtime code."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    initial_planning_rounds: int = 1
    max_replanning_rounds: int = 2
    max_verification_rounds: int = 3
    max_retrieval_calls_per_task: int = 10
    max_total_retrieval_calls: int = 100
    max_llm_calls: int = 100
    max_total_tokens: int = 200_000
    max_concurrent_llm_requests: int = 5
    max_consecutive_no_progress_rounds: int = 1
    max_active_processing_seconds: float = 300.0
    langgraph_recursion_limit: int = 50

    @field_validator(
        "initial_planning_rounds",
        "max_replanning_rounds",
        "max_verification_rounds",
        "max_retrieval_calls_per_task",
        "max_total_retrieval_calls",
        "max_llm_calls",
        "max_total_tokens",
        "max_concurrent_llm_requests",
        "max_consecutive_no_progress_rounds",
        "langgraph_recursion_limit",
    )
    @classmethod
    def positive_int(cls, value: int) -> int:
        if value < 1:
            raise ValueError("limit must be a positive integer")
        return value

    @field_validator("max_active_processing_seconds")
    @classmethod
    def positive_seconds(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("max_active_processing_seconds must be positive")
        return value


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    model_config = ConfigDict(extra="forbid")

    openai_api_key: SecretStr
    contract_analysis_model: str = "gpt-4.1-mini"
    contract_analysis_embedding_model: str = "text-embedding-3-small"
    contract_analysis_db_path: Path = Path(".runtime/checkpoints.sqlite")
    contract_analysis_log_path: Path = Path(".runtime/trace.jsonl")
    execution_limits: ExecutionLimits = Field(default_factory=ExecutionLimits)

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        limits: ExecutionLimits | None = None,
    ) -> Settings:
        if environ is None:
            load_env_files()
        env = dict(os.environ if environ is None else environ)
        api_key = env.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ConfigurationError("OPENAI_API_KEY is required")

        model = env.get("CONTRACT_ANALYSIS_MODEL", "gpt-4.1-mini").strip()
        embedding_model = env.get(
            "CONTRACT_ANALYSIS_EMBEDDING_MODEL", "text-embedding-3-small"
        ).strip()
        db_path = Path(
            env.get("CONTRACT_ANALYSIS_DB_PATH", ".runtime/checkpoints.sqlite")
        )
        log_path = Path(env.get("CONTRACT_ANALYSIS_LOG_PATH", ".runtime/trace.jsonl"))

        if not model:
            raise ConfigurationError("CONTRACT_ANALYSIS_MODEL must not be empty")
        if not embedding_model:
            raise ConfigurationError(
                "CONTRACT_ANALYSIS_EMBEDDING_MODEL must not be empty"
            )

        return cls(
            openai_api_key=SecretStr(api_key),
            contract_analysis_model=model,
            contract_analysis_embedding_model=embedding_model,
            contract_analysis_db_path=db_path,
            contract_analysis_log_path=log_path,
            execution_limits=limits or ExecutionLimits(),
        )

    def ensure_runtime_dirs(self) -> None:
        """Create parent directories for checkpoint DB and trace log."""
        self.contract_analysis_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.contract_analysis_log_path.parent.mkdir(parents=True, exist_ok=True)

    def model_dump_redacted(self) -> dict:
        """Dump settings for logs without exposing secrets."""
        data = self.model_dump(mode="json")
        data["openai_api_key"] = "***"
        return data