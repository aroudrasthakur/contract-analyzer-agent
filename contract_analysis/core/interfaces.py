"""Cross-module contracts for the single-reviewer architecture.

These protocols are the implementation boundary between workstreams.
Callers depend on the protocol. The owning workstream provides the concrete
function or class in its own package. This module does not implement them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from contract_analysis.core.models import (
    CompanyPolicy,
    ContractReport,
    ConversationMessage,
    Document,
    Evidence,
    HumanDecision,
    HumanReviewItem,
    ReviewRule,
    ReviewTurn,
    ToolCall,
    ToolResult,
    ValidationIssue,
)
from contract_analysis.core.state import ReviewState


class UnsupportedContractError(ValueError):
    """The full contract text does not fit the configured model's usable context."""


class DocumentIngestion(Protocol):
    """Workstream A. PyMuPDF extraction of every page. No chunk index."""

    def parse_pdf(self, path: str | Path) -> Document:
        """Return page text, one-based page numbers, and extraction warnings."""

    def full_contract_text(self, document: Document) -> str:
        """Return the complete contract with explicit one-based page markers."""

    def require_full_context(self, document: Document, *, model: str) -> None:
        """Raise UnsupportedContractError instead of truncating."""


class EvidenceValidation(Protocol):
    """Workstream A. Exact quote checks against original page text."""

    def validate_citations(self, state: ReviewState) -> list[ValidationIssue]:
        """Set citation match from page text. Do not judge whether the quote supports the finding."""


class RulebookSource(Protocol):
    """Workstream B. The 27 general rules and optional company policies."""

    def load_general_rules(self) -> list[ReviewRule]:
        """Return every general rule, including GEN-01..03 and CMP-01..05."""

    def load_company_policies(self, path: str | Path) -> list[CompanyPolicy]:
        """Load an optional policy file. Policies are not general-rule substitutes."""


class ReviewModel(Protocol):
    """Workstream C and D. One provider call. The graph is the loop."""

    async def complete(
        self,
        messages: list[ConversationMessage],
        *,
        model: str,
        tools: list[dict[str, object]] | None = None,
    ) -> ReviewTurn:
        """Return tool calls or structured findings from a single completion."""


class ReviewTools(Protocol):
    """Workstream D. Direct document access. No index."""

    def calculate(self, operation: str, operands: dict[str, str]) -> str:
        """Decimal arithmetic."""

    def lookup_page(self, document: Document, page_number: int) -> str:
        """Return one original page, including its one-based page number."""

    def find_exact_text(self, document: Document, query: str) -> list[Evidence]:
        """Exact substring matches with page numbers and offsets."""


class ReviewFeedback(Protocol):
    """Workstream D. Structured notes passed back into the next review turn."""

    def feedback_for_issues(self, issues: list[ValidationIssue]) -> str:
        """Text the graph stores on ReviewState.validation_feedback."""


class HumanReviewFlow(Protocol):
    """Workstream E."""

    def prepare_review_items(self, state: ReviewState) -> list[HumanReviewItem]:
        """Build packages for material ambiguities. Stable review_id values."""

    def validate_human_decision(
        self,
        decision: HumanDecision,
        review_item: HumanReviewItem,
    ) -> HumanDecision:
        """Normalize one decision. Do not alter cited contract text."""


class ReportAssembly(Protocol):
    """Workstream E. Deterministic report from checkpointed state."""

    def build_report(self, state: ReviewState) -> ContractReport:
        """Aggregate findings. Do not call a model."""


class ToolExecutor(Protocol):
    """Workstream F calls this from execute_tools. Workstream D implements it."""

    async def execute(self, call: ToolCall, state: ReviewState) -> ToolResult:
        """Run one pending tool call against the checkpointed document."""
