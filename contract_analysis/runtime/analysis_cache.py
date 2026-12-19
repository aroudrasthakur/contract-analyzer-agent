"""Isolated SQLite cache for validated autonomous analyses."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contract_analysis.core.config import Settings
from contract_analysis.core.models import (
    ARCHITECTURE_VERSION,
    ContractClassification,
    CriterionAssessment,
    CriterionCoverageEntry,
    ExtractedFact,
    FindingRecord,
    InvestigationRequest,
    IssueType,
    RuleAssignment,
    RuleOutcome,
    ValidationIssue,
    VerificationResult,
    VerifiedEvidence,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.validation.citations import validate_review_citations
from contract_analysis.validation.criterion_coverage import criterion_coverage_complete, incomplete_criterion_ids

CACHE_FILENAME = "validated_analyses.sqlite"

_MODEL_FIELDS: dict[str, type] = {
    "classification": ContractClassification,
    "rule_applicability": RuleAssignment,
    "rule_outcomes": RuleOutcome,
    "criterion_assessments": CriterionAssessment,
    "criterion_coverage": CriterionCoverageEntry,
    "extracted_facts": ExtractedFact,
    "verified_evidence": VerifiedEvidence,
    "findings": FindingRecord,
    "verification_results": VerificationResult,
    "validation_issues": ValidationIssue,
    "investigation_requests": InvestigationRequest,
}

CACHEABLE_KEYS = (
    "classification",
    "rule_applicability",
    "rule_outcomes",
    "criterion_assessments",
    "criterion_coverage",
    "extracted_facts",
    "verified_evidence",
    "findings",
    "verification_results",
    "validation_issues",
    "investigation_requests",
    "open_ended_review_status",
)


def cache_path_for(settings: Settings) -> Path:
    return settings.contract_analysis_db_path.with_name(CACHE_FILENAME)


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS validated_analyses (
            fingerprint TEXT PRIMARY KEY,
            architecture_version TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    return conn


def _dump_value(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _dump_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_dump_value(item) for item in value]
    return value


def serialize_autonomous_state(state: ReviewState) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key in CACHEABLE_KEYS:
        payload[key] = _dump_value(state.get(key))
    return payload


def _load_mapping(model: type, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    loaded: dict[str, Any] = {}
    for key, item in raw.items():
        loaded[str(key)] = model.model_validate(item)
    return loaded


def deserialize_autonomous_state(payload: dict[str, Any]) -> dict[str, Any]:
    restored: dict[str, Any] = {}
    classification = payload.get("classification")
    restored["classification"] = (
        ContractClassification.model_validate(classification) if classification else None
    )
    restored["rule_applicability"] = _load_mapping(RuleAssignment, payload.get("rule_applicability"))
    restored["rule_outcomes"] = _load_mapping(RuleOutcome, payload.get("rule_outcomes"))
    restored["criterion_assessments"] = _load_mapping(
        CriterionAssessment, payload.get("criterion_assessments")
    )
    restored["criterion_coverage"] = _load_mapping(
        CriterionCoverageEntry, payload.get("criterion_coverage")
    )
    facts = payload.get("extracted_facts") or []
    restored["extracted_facts"] = [ExtractedFact.model_validate(item) for item in facts]
    restored["verified_evidence"] = _load_mapping(VerifiedEvidence, payload.get("verified_evidence"))
    restored["findings"] = _load_mapping(FindingRecord, payload.get("findings"))
    restored["verification_results"] = _load_mapping(
        VerificationResult, payload.get("verification_results")
    )
    restored["validation_issues"] = _load_mapping(ValidationIssue, payload.get("validation_issues"))
    requests = payload.get("investigation_requests") or []
    restored["investigation_requests"] = [
        InvestigationRequest.model_validate(item) for item in requests
    ]
    restored["open_ended_review_status"] = str(payload.get("open_ended_review_status") or "")
    restored["human_decisions"] = {}
    restored["human_review_items"] = {}
    return restored


def cache_eligible(state: ReviewState) -> bool:
    if state.get("human_decisions"):
        return False
    if str(state.get("open_ended_review_status") or "") != "ASSESSED":
        return False
    coverage = state.get("criterion_coverage") or {}
    if not coverage or not criterion_coverage_complete(coverage) or incomplete_criterion_ids(state):
        return False
    if (state.get("observability_context") or {}).get("validation_errors"):
        return False
    decision = state.get("routing_decision")
    if decision and ("INCOMPLETE_RECORDED" in decision.reason_codes or "MODEL_CALL_BUDGET_EXHAUSTED" in decision.reason_codes):
        return False
    document = state.get("document")
    if document is None or not document.pages:
        return False
    if any(page.extraction_status.value != "COMPLETE" for page in document.pages):
        return False
    unresolved = [
        issue
        for issue in (state.get("validation_issues") or {}).values()
        if not str(issue.explanation).startswith("Resolved:")
        and issue.issue_type
        in {IssueType.INVALID_CITATION, IssueType.INCOMPLETE_ANALYSIS, IssueType.EXTRACTION_FAILURE}
    ]
    if unresolved:
        return False
    findings = [
        record.current
        for record in (state.get("findings") or {}).values()
        if not record.current.retracted
    ]
    if any(finding.status.value == "UNVERIFIED" for finding in findings):
        return False
    return True


def revalidate_cached_state(state: ReviewState) -> bool:
    if not cache_eligible(state):
        return False
    issues = validate_review_citations(state)
    return not any(issue.issue_type == IssueType.INVALID_CITATION for issue in issues)


class ValidatedAnalysisCache:
    """Fingerprint-keyed SQLite store. Failures must not interrupt analysis."""

    def __init__(self, settings: Settings) -> None:
        self.path = cache_path_for(settings)

    def lookup(self, fingerprint: str) -> dict[str, Any] | None:
        if not fingerprint:
            return None
        try:
            conn = _connect(self.path)
        except sqlite3.Error:
            return None
        try:
            row = conn.execute(
                "SELECT architecture_version, payload FROM validated_analyses WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
        except sqlite3.Error:
            return None
        finally:
            conn.close()
        if row is None:
            return None
        version, raw = row
        if str(version) != ARCHITECTURE_VERSION:
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            self.invalidate(fingerprint)
            return None
        if not isinstance(payload, dict):
            self.invalidate(fingerprint)
            return None
        return payload

    def invalidate(self, fingerprint: str) -> None:
        try:
            conn = _connect(self.path)
            try:
                conn.execute("DELETE FROM validated_analyses WHERE fingerprint = ?", (fingerprint,))
            finally:
                conn.close()
        except sqlite3.Error:
            return

    def commit_or_get(self, fingerprint: str, payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        """Insert payload if absent. Return (canonical payload, wrote_new)."""
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        created = datetime.now(timezone.utc).isoformat()
        conn = _connect(self.path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT payload FROM validated_analyses WHERE fingerprint = ?",
                (fingerprint,),
            ).fetchone()
            if existing is not None:
                conn.execute("COMMIT")
                loaded = json.loads(existing[0])
                return loaded if isinstance(loaded, dict) else payload, False
            conn.execute(
                """
                INSERT INTO validated_analyses (fingerprint, architecture_version, payload, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (fingerprint, ARCHITECTURE_VERSION, encoded, created),
            )
            conn.execute("COMMIT")
            return payload, True
        except Exception:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()
