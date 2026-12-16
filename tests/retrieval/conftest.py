from __future__ import annotations

from dataclasses import dataclass, field

from contract_analysis.core.config import ExecutionLimits
from contract_analysis.retrieval.runtime_protocol import BudgetExhaustedError


@dataclass
class MockRetrievalRuntime:
    """Test double for embedding and retrieval budget enforcement."""

    limits: ExecutionLimits = field(default_factory=ExecutionLimits)
    total_calls: int = 0
    calls_by_task: dict[str, int] = field(default_factory=dict)
    embedding_fn: object | None = None

    def reserve_retrieval_call(self, task_id: str) -> None:
        self.total_calls += 1
        if self.total_calls > self.limits.max_total_retrieval_calls:
            raise BudgetExhaustedError("total retrieval budget exhausted")
        if task_id:
            count = self.calls_by_task.get(task_id, 0) + 1
            self.calls_by_task[task_id] = count
            if count > self.limits.max_retrieval_calls_per_task:
                raise BudgetExhaustedError("task retrieval budget exhausted")

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_id: str | None = None,
    ) -> list[list[float]]:
        if self.embedding_fn is not None:
            result = self.embedding_fn(texts)
            if hasattr(result, "__await__"):
                return await result  # type: ignore[misc]
            return result  # type: ignore[return-value]
        vectors: list[list[float]] = []
        for text in texts:
            lowered = text.lower()
            vec = [
                float(lowered.count("payment")),
                float(lowered.count("liability")),
                float(lowered.count("termination")),
                float(len(lowered) % 7),
            ]
            vectors.append(vec)
        return vectors