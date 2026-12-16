from __future__ import annotations

import pytest

from contract_analysis.core.ids import sha256_bytes, stable_id
from contract_analysis.core.models import (
    ChunkTag,
    ClauseChunk,
    SearchFilters,
    SourceSpan,
    SpecialistRole,
)
from contract_analysis.retrieval import BudgetExhaustedError, build_indexes
from contract_analysis.retrieval.indexes import segment_text_for_embedding
from contract_analysis.retrieval.tokenize import tokenize
from tests.retrieval.conftest import MockRetrievalRuntime

DOC_ID = sha256_bytes(b"retrieval-doc")


def _chunk(section_id: str, heading: str, text: str, *, page: int = 1) -> ClauseChunk:
    chunk_id = stable_id("chunk", DOC_ID, section_id, heading)
    return ClauseChunk(
        chunk_id=chunk_id,
        document_id=DOC_ID,
        section_id=section_id,
        heading=heading,
        parent_section_id=None,
        text=text,
        page_numbers=[page],
        source_spans=[
            SourceSpan(page_number=page, start_offset=0, end_offset=max(len(text), 1))
        ],
    )


@pytest.fixture
def sample_chunks() -> list[ClauseChunk]:
    return [
        _chunk("1", "Payment", "The Client shall pay $10,000 within 30 days.", page=1),
        _chunk(
            "2",
            "Liability",
            "Provider limitation of liability shall not exceed fees paid.",
            page=2,
        ),
        _chunk("3", "Termination", "Either party may terminate upon 60 days notice.", page=3),
    ]


async def test_build_indexes_and_hybrid_search(sample_chunks: list[ClauseChunk]) -> None:
    runtime = MockRetrievalRuntime()
    service = await build_indexes(sample_chunks, runtime)
    results = await service.search("payment fees", top_k=5, task_id="task-a")

    assert len(results) <= 5
    assert results[0].chunk.section_id == "1"
    assert results[0].score > 0
    assert results[0].rank == 1


async def test_lookup_clause_canonical_section(sample_chunks: list[ClauseChunk]) -> None:
    runtime = MockRetrievalRuntime()
    service = await build_indexes(sample_chunks, runtime)
    found = await service.lookup_clause("Section 2", task_id="task-a")
    assert len(found) == 1
    assert found[0].section_id == "2"


async def test_get_chunk_by_id(sample_chunks: list[ClauseChunk]) -> None:
    runtime = MockRetrievalRuntime()
    service = await build_indexes(sample_chunks, runtime)
    chunk = await service.get_chunk(sample_chunks[1].chunk_id, task_id="task-a")
    assert chunk.section_id == "2"


async def test_search_filters_section_and_page(sample_chunks: list[ClauseChunk]) -> None:
    runtime = MockRetrievalRuntime()
    service = await build_indexes(sample_chunks, runtime)
    filters = SearchFilters(section_ids=["3"], page_numbers=[99])
    results = await service.search("termination", filters=filters, task_id="task-a")
    assert results == []


async def test_search_filters_rule_and_role(sample_chunks: list[ClauseChunk]) -> None:
    runtime = MockRetrievalRuntime()
    tags = {
        sample_chunks[0].chunk_id: ChunkTag(
            chunk_id=sample_chunks[0].chunk_id,
            rule_ids=["RULE_PAY"],
            agent_roles=[SpecialistRole.FINANCIAL],
            rationale="payment clause",
        )
    }
    service = await build_indexes(sample_chunks, runtime, chunk_tags=tags)
    no_match = await service.search(
        "payment",
        filters=SearchFilters(rule_ids=["RULE_OTHER"]),
        task_id="task-a",
    )
    assert no_match == []
    yes_match = await service.search(
        "payment",
        filters=SearchFilters(rule_ids=["RULE_PAY"]),
        task_id="task-a",
    )
    assert yes_match and yes_match[0].chunk.chunk_id == sample_chunks[0].chunk_id


async def test_cache_hits_still_count_budget(sample_chunks: list[ClauseChunk]) -> None:
    runtime = MockRetrievalRuntime()
    service = await build_indexes(sample_chunks, runtime)
    await service.search("payment", task_id="task-a")
    await service.search("payment", task_id="task-a")
    assert runtime.total_calls == 2


async def test_retrieval_budget_enforced(sample_chunks: list[ClauseChunk]) -> None:
    from contract_analysis.core.config import ExecutionLimits

    runtime = MockRetrievalRuntime(
        limits=ExecutionLimits(
            unlimited_execution=False,
            max_retrieval_calls_per_task=1,
            max_total_retrieval_calls=100,
        )
    )
    service = await build_indexes(sample_chunks, runtime)
    await service.search("payment", task_id="task-a")
    with pytest.raises(BudgetExhaustedError):
        await service.search("termination", task_id="task-a")


async def test_embedding_failure_degrades_to_keyword(sample_chunks: list[ClauseChunk]) -> None:
    runtime = MockRetrievalRuntime()

    async def boom(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding down")

    runtime.embedding_fn = boom
    service = await build_indexes(sample_chunks, runtime)
    assert service.semantic_degraded
    results = await service.search("liability limitation", top_k=3, task_id="task-a")
    assert results
    assert results[0].vector_score == 0.0


def test_tokenize_preserves_money_and_section_numbers() -> None:
    tokens = tokenize("Section 4.2(a) fee is $1,234.56")
    assert "4.2(a)" in tokens
    assert "$1,234.56" in tokens


def test_segment_text_for_embedding_splits_long_clause() -> None:
    long_text = "word " * 5000
    segments = segment_text_for_embedding(long_text, max_chars=1000)
    assert len(segments) > 1