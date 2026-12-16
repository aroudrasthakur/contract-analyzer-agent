"""Pydantic structured outputs for agent LLM steps."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.core.models import (
    FindingStatus,
    IssueType,
    Severity,
    Verdict,
)

_BASE = ConfigDict(extra="forbid")


class EvidenceDraft(BaseModel):
    model_config = _BASE

    chunk_id: str
    section_id: str
    page_number: int
    exact_quote: str


class FindingDraft(BaseModel):
    model_config = ConfigDict(extra="ignore")

    rule_id: str
    title: str
    observation: str
    status: FindingStatus
    severity: Severity
    reasoning: str
    evidence: list[EvidenceDraft] = Field(default_factory=list)
    related_chunk_ids: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    alternative_interpretations: list[str] = Field(default_factory=list)
    recommended_action: str = ""


class SpecialistFindingsOutput(BaseModel):
    model_config = _BASE

    findings: list[FindingDraft]


class VerificationIssueDraft(BaseModel):
    model_config = _BASE

    issue_type: IssueType
    explanation: str
    related_chunk_ids: list[str] = Field(default_factory=list)
    suggested_followup: str = ""
    requires_human_review: bool = False


class VerificationEvidenceDraft(BaseModel):
    """Quote the verifier wants attached. Offsets are resolved against the document."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str = ""
    section_id: str = ""
    page_number: int = 1
    exact_quote: str = ""


class VerificationOutput(BaseModel):
    model_config = _BASE

    finding_id: str
    verdict: Verdict
    explanation: str
    additional_evidence: list[VerificationEvidenceDraft] = Field(default_factory=list)
    validation_issues: list[VerificationIssueDraft] = Field(default_factory=list)