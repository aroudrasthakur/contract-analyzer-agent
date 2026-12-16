"""Deterministic meaningful-progress detection."""

from __future__ import annotations

import hashlib
import json
from typing import Iterable

from contract_analysis.core.models import (
    Finding,
    FindingRecord,
    FindingStatus,
    ValidationIssue,
    VerificationResult,
)


def _hash_signature(parts: dict) -> str:
    raw = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def finding_status_signature(finding: Finding) -> str | None:
    """Material status transitions only; wording-only edits are not progress."""
    return _hash_signature(
        {
            "kind": "finding_status",
            "finding_id": finding.finding_id,
            "status": finding.status.value,
            "severity": finding.severity.value,
        }
    )


def verified_finding_signature(result: VerificationResult) -> str:
    return _hash_signature(
        {
            "kind": "verified_finding",
            "finding_id": result.finding_id,
            "verdict": result.verdict.value,
        }
    )


def validated_evidence_signature(finding: Finding) -> list[str]:
    signatures: list[str] = []
    for evidence in finding.evidence:
        signatures.append(
            _hash_signature(
                {
                    "kind": "validated_evidence",
                    "finding_id": finding.finding_id,
                    "chunk_id": evidence.chunk_id,
                    "page_number": evidence.page_number,
                    "start": evidence.start_offset,
                    "end": evidence.end_offset,
                }
            )
        )
    return signatures


def rule_evaluation_signature(rule_id: str, *, finding_ids: Iterable[str]) -> str:
    return _hash_signature(
        {
            "kind": "rule_evaluation",
            "rule_id": rule_id,
            "finding_ids": sorted(finding_ids),
        }
    )


def resolved_validation_signature(issue: ValidationIssue) -> str | None:
    if issue.requires_human_review:
        return None
    return _hash_signature(
        {
            "kind": "validation_resolved",
            "issue_id": issue.issue_id,
            "issue_type": issue.issue_type.value,
        }
    )


def substantive_chunk_review_signature(chunk_id: str, *, task_id: str) -> str:
    return _hash_signature(
        {
            "kind": "chunk_reviewed",
            "chunk_id": chunk_id,
            "task_id": task_id,
        }
    )


def signatures_from_finding_records(
    records: dict[str, FindingRecord],
    *,
    previous_revisions: dict[str, int] | None = None,
) -> list[str]:
    """Emit progress signatures for finding records versus prior revision ids."""
    prev = previous_revisions or {}
    out: list[str] = []
    for finding_id, record in records.items():
        prior_rev = prev.get(finding_id)
        if prior_rev is None or record.current_revision > prior_rev:
            sig = finding_status_signature(record.current)
            if sig:
                out.append(sig)
            if record.current.status in (
                FindingStatus.RISK_IDENTIFIED,
                FindingStatus.AMBIGUOUS,
                FindingStatus.CLEAR,
            ):
                out.extend(validated_evidence_signature(record.current))
    return out


class ProgressTracker:
    """Track meaningful progress across iterations."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    @property
    def seen_count(self) -> int:
        return len(self._seen)

    def observe(self, signatures: Iterable[str]) -> int:
        """Record new signatures; return count of newly observed progress."""
        new_count = 0
        for signature in signatures:
            if signature in self._seen:
                continue
            self._seen.add(signature)
            new_count += 1
        return new_count

    def end_iteration(self, *, new_signatures: Iterable[str]) -> bool:
        """Return True when the iteration produced meaningful progress."""
        return self.observe(new_signatures) > 0