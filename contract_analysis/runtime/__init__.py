"""Runtime guardrails and instrumentation."""

from contract_analysis.runtime.active_time import ActiveTimeTracker
from contract_analysis.runtime.budget import (
    PLANNING_TASK_ID,
    VERIFICATION_TASK_ID,
    BudgetManager,
    LLMReservationLedger,
)
from contract_analysis.runtime.checkpoints import (
    BudgetLedgerStore,
    CheckpointFactory,
    CheckpointSession,
    ResumeGuard,
    clear_analysis_thread,
)
from contract_analysis.runtime.adapter import RuntimeAdapter
from contract_analysis.runtime.context import Runtime
from contract_analysis.runtime.embedding_gateway import EmbeddingGateway
from contract_analysis.runtime.errors import (
    ActiveTimeExhaustedError,
    AnalysisTerminatedError,
    BudgetExhaustedError,
    LLMConfigurationError,
)
from contract_analysis.runtime.events import JsonlEventLogger
from contract_analysis.runtime.llm_gateway import LLMGateway
from contract_analysis.runtime.progress import ProgressTracker
from contract_analysis.runtime.retrieval_gateway import (
    RetrievalBackend,
    RetrievalGateway,
    normalize_query_fingerprint,
)
from contract_analysis.runtime.termination import TerminationReason
from contract_analysis.runtime.token_estimate import (
    estimate_tokens_from_messages,
    estimate_tokens_from_text,
)

__all__ = [
    "ActiveTimeExhaustedError",
    "ActiveTimeTracker",
    "AnalysisTerminatedError",
    "BudgetExhaustedError",
    "BudgetLedgerStore",
    "BudgetManager",
    "CheckpointFactory",
    "CheckpointSession",
    "clear_analysis_thread",
    "EmbeddingGateway",
    "JsonlEventLogger",
    "LLMConfigurationError",
    "LLMGateway",
    "LLMReservationLedger",
    "PLANNING_TASK_ID",
    "ProgressTracker",
    "ResumeGuard",
    "RetrievalBackend",
    "RetrievalGateway",
    "Runtime",
    "RuntimeAdapter",
    "TerminationReason",
    "VERIFICATION_TASK_ID",
    "estimate_tokens_from_messages",
    "estimate_tokens_from_text",
    "normalize_query_fingerprint",
]