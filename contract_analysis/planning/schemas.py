"""Structured LLM response models for planning."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from contract_analysis.core.models import (
    ChunkTag,
    ContractClassification,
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