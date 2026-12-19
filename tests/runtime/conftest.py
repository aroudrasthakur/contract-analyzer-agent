"""Runtime test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from contract_analysis.core.config import ExecutionLimits, Settings


@pytest.fixture
def runtime_env(tmp_path: Path) -> dict[str, str]:
    return {
        "OPENAI_API_KEY": "sk-test-runtime-key",
        "CONTRACT_ANALYSIS_DB_PATH": str(tmp_path / "checkpoints.sqlite"),
        "CONTRACT_ANALYSIS_LOG_PATH": str(tmp_path / "trace.jsonl"),
    }


@pytest.fixture
def settings(runtime_env: dict[str, str]) -> Settings:
    return Settings.from_env(
        runtime_env,
        limits=ExecutionLimits(langgraph_recursion_limit=10),
    )


@pytest.fixture
def doc_id() -> str:
    return "ab" * 32


@pytest.fixture
def sample_document():
    from contract_analysis.core.models import Document, ExtractionStatus, Page
    from tests.core.conftest import CLAUSE_TEXT, DOC_ID

    return Document(
        document_id=DOC_ID,
        filename="inline-fixture.pdf",
        page_count=1,
        pages=[
            Page(
                page_number=1,
                text=CLAUSE_TEXT,
                extraction_status=ExtractionStatus.COMPLETE,
            )
        ],
        extraction_warnings=[],
    )
