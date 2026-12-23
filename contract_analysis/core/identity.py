"""Canonical identity, party-name, and application-owned field helpers."""

from __future__ import annotations

import re
from typing import Iterable

from contract_analysis.core.models import (
    ContractClassification,
    Finding,
    HumanResolutionStatus,
    InterpretationStatus,
)

GENERIC_PARTY_LABELS = frozenset(
    {
        "customer",
        "provider",
        "client",
        "vendor",
        "supplier",
        "buyer",
        "seller",
        "party",
        "the customer",
        "the provider",
        "the client",
        "the vendor",
    }
)

_LEGAL_ENTITY_RE = re.compile(
    r"\b([A-Z][\w&.'-]*(?:\s+[A-Z][\w&.'-]*)*\s+"
    r"(?:LLC|L\.L\.C\.|Inc\.?|Ltd\.?|Corp\.?|Corporation|Limited|LLP|L\.P\.|LP|PLC))\b"
)

_SUBSTANTIVE_FINDING_FIELDS = (
    "status",
    "observation",
    "reasoning",
    "evidence",
    "related_evidence",
    "conflicting_evidence",
    "alternative_interpretations",
    "calculation_records",
    "missing_information",
)


class IdentityError(ValueError):
    """Raised when a canonical identity or reference is invalid."""


def require_id(value: str | None, *, kind: str) -> str:
    text = (value or "").strip()
    if not text:
        raise IdentityError(f"{kind} must not be empty")
    return text


def is_generic_party_label(name: str) -> bool:
    return name.strip().lower() in GENERIC_PARTY_LABELS


def legal_entity_names(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for match in _LEGAL_ENTITY_RE.finditer(text or ""):
        name = " ".join(match.group(1).split())
        key = name.lower()
        if key not in seen:
            seen.add(key)
            found.append(name)
    return found


def _party_key(name: str) -> str:
    return " ".join(name.strip().lower().split())


def dedupe_parties(parties: Iterable[str]) -> list[str]:
    """Keep first occurrence of each party label; drop role duplicates of a legal name."""
    ordered: list[str] = []
    seen: set[str] = set()
    legal_present = False
    pending_roles: list[str] = []
    for raw in parties:
        name = str(raw).strip()
        if not name:
            continue
        key = _party_key(name)
        if key in seen:
            continue
        if is_generic_party_label(name):
            pending_roles.append(name)
            seen.add(key)
            continue
        legal_present = True
        seen.add(key)
        ordered.append(name)
    if not legal_present:
        ordered.extend(pending_roles)
    return ordered


def preserve_party_names(existing: list[str], incoming: list[str]) -> list[str]:
    """Keep established legal names when a correction only restates generic roles."""
    prior = dedupe_parties(existing)
    update = dedupe_parties(incoming)
    if not update:
        return list(prior)
    prior_legal = [name for name in prior if not is_generic_party_label(name)]
    incoming_legal = [name for name in update if not is_generic_party_label(name)]
    if prior_legal and not incoming_legal:
        return list(prior_legal)
    if incoming_legal:
        return list(incoming_legal)
    return list(update)


def preserve_classification(
    existing: ContractClassification | None,
    incoming: ContractClassification | None,
) -> ContractClassification | None:
    """Merge classification without dropping established legal party names."""
    if incoming is None:
        return existing
    if existing is None:
        if not (incoming.explanation or "").strip():
            return incoming
        return incoming.model_copy(
            update={"explanation": _restore_legal_names("", incoming.explanation)}
        )
    explanation = incoming.explanation
    if not (explanation or "").strip():
        explanation = existing.explanation
    else:
        explanation = _restore_legal_names(existing.explanation, explanation)
    evidence = incoming.evidence if incoming.evidence else existing.evidence
    secondary = (
        incoming.secondary_types if incoming.secondary_types else existing.secondary_types
    )
    return incoming.model_copy(
        update={
            "explanation": explanation,
            "evidence": list(evidence),
            "secondary_types": list(secondary),
        }
    )


def _restore_legal_names(existing_explanation: str, incoming_explanation: str) -> str:
    established = legal_entity_names(existing_explanation)
    if not established:
        return incoming_explanation
    incoming_legal = {name.lower() for name in legal_entity_names(incoming_explanation)}
    missing = [name for name in established if name.lower() not in incoming_legal]
    if not missing:
        return incoming_explanation
    incoming_lower = incoming_explanation.lower()
    uses_generic = any(label in incoming_lower for label in GENERIC_PARTY_LABELS)
    if not uses_generic and incoming_legal:
        return incoming_explanation
    restored = incoming_explanation.rstrip()
    suffix = "; ".join(missing)
    if restored:
        return f"{restored} Parties: {suffix}."
    return f"Parties: {suffix}."


def finding_substantively_changed(previous: Finding, current: Finding) -> bool:
    """Return True when assertion or supporting evidence changed materially."""
    for field in _SUBSTANTIVE_FINDING_FIELDS:
        if getattr(previous, field) != getattr(current, field):
            return True
    return False


def preserve_application_owned_finding(previous: Finding, incoming: Finding) -> Finding:
    """Keep application-owned resolution fields and established party names."""
    updates: dict[str, object] = {}
    if (
        incoming.human_resolution == HumanResolutionStatus.NOT_REQUIRED
        and previous.human_resolution != HumanResolutionStatus.NOT_REQUIRED
    ):
        updates["human_resolution"] = previous.human_resolution
    if (
        incoming.interpretation_status == InterpretationStatus.NOT_REQUIRED
        and previous.interpretation_status != InterpretationStatus.NOT_REQUIRED
    ):
        updates["interpretation_status"] = previous.interpretation_status
    preserved_parties = preserve_party_names(
        list(previous.affected_parties), list(incoming.affected_parties)
    )
    if preserved_parties != list(incoming.affected_parties):
        updates["affected_parties"] = preserved_parties
    if updates:
        return incoming.model_copy(update=updates)
    return incoming


def reject_duplicate_ids(ids: Iterable[str], *, kind: str) -> None:
    seen: set[str] = set()
    for raw in ids:
        value = require_id(raw, kind=kind)
        if value in seen:
            raise IdentityError(f"duplicate {kind} {value}")
        seen.add(value)
