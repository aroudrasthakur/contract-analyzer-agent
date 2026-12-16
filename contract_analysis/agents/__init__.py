"""Specialist and verification agents."""

from contract_analysis.agents.prompts import (
    COMPLETENESS_SPECIALIST_PROMPT,
    FINANCIAL_SPECIALIST_PROMPT,
    LEGAL_RISK_SPECIALIST_PROMPT,
    LIFECYCLE_SPECIALIST_PROMPT,
    OBLIGATIONS_SPECIALIST_PROMPT,
    ROLE_IDENTIFIER_TO_SPECIALIST,
    SHARED_SYSTEM_PROMPT,
    SPECIALIST_PROMPTS,
    VERIFICATION_AGENT_PROMPT,
    compose_specialist_messages,
    compose_verification_messages,
    composed_specialist_user_text,
    specialist_prompt_for_role,
)
from contract_analysis.agents.runtime import AgentRuntime, LLMResponse, LLMToolCall
from contract_analysis.agents.schemas import (
    EvidenceDraft,
    FindingDraft,
    SpecialistFindingsOutput,
    VerificationOutput,
)
from contract_analysis.agents.specialist import analyze_task
from contract_analysis.agents.tools import (
    TOOL_CALCULATOR,
    TOOL_GET_CHUNK,
    TOOL_HYBRID_SEARCH,
    TOOL_KEYWORD_SEARCH,
    TOOL_LOOKUP_CLAUSE,
    TOOL_SEMANTIC_SEARCH,
    allowed_tools_for_role,
    allowed_tools_for_verification,
)
from contract_analysis.agents.verification import verify_findings

__all__ = [
    "AgentRuntime",
    "COMPLETENESS_SPECIALIST_PROMPT",
    "EvidenceDraft",
    "FINANCIAL_SPECIALIST_PROMPT",
    "FindingDraft",
    "LEGAL_RISK_SPECIALIST_PROMPT",
    "LIFECYCLE_SPECIALIST_PROMPT",
    "LLMResponse",
    "LLMToolCall",
    "OBLIGATIONS_SPECIALIST_PROMPT",
    "ROLE_IDENTIFIER_TO_SPECIALIST",
    "SHARED_SYSTEM_PROMPT",
    "SPECIALIST_PROMPTS",
    "SpecialistFindingsOutput",
    "TOOL_CALCULATOR",
    "TOOL_GET_CHUNK",
    "TOOL_HYBRID_SEARCH",
    "TOOL_KEYWORD_SEARCH",
    "TOOL_LOOKUP_CLAUSE",
    "TOOL_SEMANTIC_SEARCH",
    "VERIFICATION_AGENT_PROMPT",
    "VerificationOutput",
    "allowed_tools_for_role",
    "allowed_tools_for_verification",
    "analyze_task",
    "compose_specialist_messages",
    "compose_verification_messages",
    "composed_specialist_user_text",
    "specialist_prompt_for_role",
    "verify_findings",
]