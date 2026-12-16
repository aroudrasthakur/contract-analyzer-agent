"""Structured LLM response models for planning."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.core.models import (
    ChunkTag,
    Confidence,
    ContractClassification,
    ContractType,
    RuleAssignment,
    SpecialistRole,
)

_BASE = ConfigDict(extra="forbid")


class TaskDraft(BaseModel):
    model_config = _BASE

    agent_role: SpecialistRole
    rule_ids: list[str]
    initial_chunk_ids: list[str] = Field(default_factory=list)
    objective: str
    previous_finding_ids: list[str] = Field(default_factory=list)
    validation_feedback: str = ""


class PlanDraft(BaseModel):
    """Planner LLM structured output (task IDs assigned deterministically later)."""

    model_config = _BASE

    classification: ContractClassification
    rule_assignments: list[RuleAssignment]
    chunk_tags: list[ChunkTag]
    tasks: list[TaskDraft]


class PlanningEvidenceDraft(BaseModel):
    """Relaxed evidence rows from the planner LLM (resolved against the parsed document)."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: str = ""
    section_id: str = ""
    page_number: int = 1
    exact_quote: str = ""
    start_offset: int = 0
    end_offset: int = 0
    document_id: str = ""


class PlanningClassificationDraft(BaseModel):
    model_config = _BASE

    primary_type: ContractType
    secondary_types: list[ContractType] = Field(default_factory=list)
    confidence: Confidence
    explanation: str
    evidence: list[PlanningEvidenceDraft] = Field(default_factory=list)


class PlanningRuleAssignmentDraft(BaseModel):
    model_config = _BASE

    rule_id: str
    applicable: bool
    applicability_reason: str
    initial_chunk_ids: list[str] = Field(default_factory=list)
    supporting_evidence: list[PlanningEvidenceDraft] = Field(default_factory=list)


class PlanDraftLlm(BaseModel):
    """Structured planner response before document-grounded evidence normalization."""

    model_config = _BASE

    classification: PlanningClassificationDraft
    rule_assignments: list[PlanningRuleAssignmentDraft]
    chunk_tags: list[ChunkTag]
    tasks: list[TaskDraft]