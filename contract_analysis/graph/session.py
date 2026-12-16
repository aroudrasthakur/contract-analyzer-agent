"""In-memory analysis session bound to graph runtime (not checkpointed)."""

from __future__ import annotations

from dataclasses import dataclass, field

from contract_analysis.core.models import (
    ChunkTag,
    ClauseChunk,
    CompanyPolicy,
    ContractClassification,
    Document,
    FindingRecord,
    ReviewRule,
)
from contract_analysis.core.state import AnalysisState


@dataclass
class AnalysisSession:
    analysis_id: str
    document: Document
    clause_chunks: list[ClauseChunk]
    review_rules: list[ReviewRule]
    company_policies: list[CompanyPolicy] | None = None
    classification: ContractClassification | None = None
    findings: dict[str, FindingRecord] = field(default_factory=dict)
    chunk_tags: dict[str, ChunkTag] = field(default_factory=dict)
    iteration: int = 0

    @classmethod
    def from_state(cls, state: AnalysisState) -> AnalysisSession:
        return cls(
            analysis_id=state["analysis_id"],
            document=state["document"],
            clause_chunks=list(state.get("clause_chunks") or []),
            review_rules=list(state.get("review_rules") or []),
            company_policies=state.get("company_policies"),
            classification=state.get("classification"),
            findings=dict(state.get("findings") or {}),
            chunk_tags=dict(state.get("chunk_tags") or {}),
            iteration=int(state.get("iteration", 0)),
        )

    def apply_state_updates(self, state: AnalysisState) -> None:
        self.classification = state.get("classification") or self.classification
        self.findings = dict(state.get("findings") or self.findings)
        self.chunk_tags = dict(state.get("chunk_tags") or self.chunk_tags)
        self.iteration = int(state.get("iteration", self.iteration))

    def to_state_slice(self, state: AnalysisState) -> AnalysisState:
        """Merge session view back into mutable state fields specialists require."""
        merged = dict(state)
        merged["findings"] = self.findings
        merged["classification"] = self.classification
        merged["chunk_tags"] = self.chunk_tags
        merged["iteration"] = self.iteration
        return merged  # type: ignore[return-value]