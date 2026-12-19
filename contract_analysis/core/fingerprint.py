"""Canonical analysis fingerprinting for reproducibility and later cache keys."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

from contract_analysis.core.models import AnalysisFingerprint, CompanyPolicy, Document

VALIDATION_IMPLEMENTATION_ID = "deterministic-review-validation-3"
SCHEMA_VERSION = "review-response-1"


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_mapping(value: Mapping[str, Any] | list[Any] | str) -> str:
    if isinstance(value, str):
        return sha256_text(value)
    return sha256_text(canonical_json(value))


def policy_hash(policies: list[CompanyPolicy] | None) -> str:
    if not policies:
        return "no-policy"
    payload = [policy.model_dump(mode="json") for policy in policies]
    payload.sort(key=lambda item: str(item.get("policy_id") or ""))
    return hash_mapping(payload)


def build_analysis_fingerprint(
    *,
    document: Document,
    rulebook_payload: Any,
    policies: list[CompanyPolicy] | None,
    model_id: str,
    model_parameters: Mapping[str, Any],
    prompt_text: str,
    tool_definitions: Any,
    review_date: str | None = None,
    model_provider: str = "openai",
) -> AnalysisFingerprint:
    pdf_hash = document.document_id
    normalized = document.normalized_content_hash or hash_mapping(
        [{"page_number": page.page_number, "text": page.text} for page in document.pages]
    )
    rulebook_hash = hash_mapping(rulebook_payload)
    from contract_analysis.agents.review_schemas import ReviewResponse, TargetedReviewResponse, InvestigationResponse
    from contract_analysis.agents.provider_schema import provider_response_format, WIRE_SCHEMA_VERSION
    schema_hash = hash_mapping({
        "version": SCHEMA_VERSION,
        "wire_version": WIRE_SCHEMA_VERSION,
        "provider_formats": {cls.__name__: provider_response_format(cls.__name__) for cls in (ReviewResponse, TargetedReviewResponse, InvestigationResponse)},
        **{cls.__name__: cls.model_json_schema() for cls in (ReviewResponse, TargetedReviewResponse, InvestigationResponse)},
    })
    prompt_hash = sha256_text(prompt_text)
    tool_hash = hash_mapping(tool_definitions)
    payload = {
        "pdf_hash": pdf_hash,
        "normalized_document_hash": normalized,
        "rulebook_hash": rulebook_hash,
        "policy_hash": policy_hash(policies),
        "review_date": review_date,
        "parser_id": document.parser_id,
        "parser_config": document.parser_config,
        "model_provider": model_provider,
        "model_id": model_id,
        "model_parameters": dict(model_parameters),
        "schema_hash": schema_hash,
        "prompt_hash": prompt_hash,
        "tool_hash": tool_hash,
        "validation_id": VALIDATION_IMPLEMENTATION_ID,
    }
    fingerprint = hash_mapping(payload)
    return AnalysisFingerprint(
        fingerprint=fingerprint,
        pdf_hash=pdf_hash,
        normalized_document_hash=normalized,
        rulebook_hash=rulebook_hash,
        policy_hash=policy_hash(policies),
        review_date=review_date,
        parser_id=document.parser_id,
        model_provider=model_provider,
        model_id=model_id,
        schema_hash=schema_hash,
        prompt_hash=prompt_hash,
        tool_hash=tool_hash,
        validation_id=VALIDATION_IMPLEMENTATION_ID,
    )
