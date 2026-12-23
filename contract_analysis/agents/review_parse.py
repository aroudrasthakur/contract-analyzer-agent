"""Strict structured-review parsing and deterministic materialization."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from contract_analysis.agents.review_schema import schema_fingerprint, structured_review_json_schema
from contract_analysis.agents.review_schemas import (
    ClassificationReview,
    EvidenceQuote,
    FindingReview,
    RuleAssignmentReview,
    StructuredReview,
    VerificationResultReview,
)
from contract_analysis.core.models import (
    CalculationRecord,
    CitationMatchStatus,
    ContractClassification,
    CriterionAssessment,
    Document,
    Evidence,
    Finding,
    FindingStatus,
    RuleAssignment,
    RuleOutcome,
    VerificationResult,
    current_semantic_verification,
)
from contract_analysis.ingestion.lookup import (
    citation_is_absence_commentary,
    recover_citation_matches,
    strip_presentation_markers,
)
from contract_analysis.rules import registry


def parse_review_draft(content: str) -> tuple[StructuredReview | None, str | None]:
    """Validate assistant content against StructuredReview. No extraction or repair."""
    text = content or ""
    if not text.strip():
        return None, "structured review output was empty"
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None, "structured review output was not valid JSON"
    if not isinstance(payload, dict):
        return None, "structured review output was not a JSON object"
    try:
        return StructuredReview.model_validate_json(text), None
    except ValidationError as exc:
        return None, format_schema_errors(exc)


def format_schema_errors(exc: ValidationError) -> str:
    lines = ["structured review output failed schema validation:"]
    for error in exc.errors():
        lines.append(_format_schema_error(error))
    return "\n".join(lines)


def schema_error_paths(exc: ValidationError) -> list[str]:
    return [_format_loc(error.get("loc") or ()) for error in exc.errors()]


def _format_schema_error(error: dict[str, Any]) -> str:
    loc = _format_loc(error.get("loc") or ())
    received = error.get("input")
    expected = _expected_type(error)
    if expected and received is not None and not isinstance(received, (dict, list)):
        detail = f"Expected {expected}, received {_json_type(received)}."
    else:
        detail = str(error.get("msg") or "invalid value")
        if not detail.endswith("."):
            detail = f"{detail}."
    return f"{loc}: {detail}" if loc else detail


def _format_loc(loc: tuple[Any, ...] | list[Any]) -> str:
    rendered = ""
    for part in loc:
        if isinstance(part, int):
            rendered += f"[{part}]"
        elif rendered:
            rendered += f".{part}"
        else:
            rendered = str(part)
    return rendered


def _expected_type(error: dict[str, Any]) -> str | None:
    mapping = {
        "bool_type": "boolean",
        "int_type": "integer",
        "string_type": "string",
        "list_type": "array",
        "dict_type": "object",
        "float_type": "number",
    }
    return mapping.get(str(error.get("type") or ""))


def _json_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if value is None:
        return "null"
    return type(value).__name__


def current_schema_fingerprint() -> str:
    return schema_fingerprint(structured_review_json_schema())


def ground_quote(
    document: Document,
    draft: EvidenceQuote,
) -> list[Evidence]:
    """
    Build Evidence from a reviewer quotation.

    Unique source matches receive original page offsets. Noisy citations that
    embed verbatim source language are reduced to those original page slices.
    Absence commentary is dropped. Unlocated quotations are kept with
    UNCHECKED status so citation validation can report them.
    """
    quote = strip_presentation_markers((draft.exact_quote or "").strip("\n"))
    quote = quote.strip().strip("\"'`")
    if not quote.strip():
        return []
    page_number = draft.page_number if draft.page_number >= 1 else 1
    section_id = draft.section_id or ""

    matches = recover_citation_matches(document, quote, page_number=page_number)
    if matches:
        grounded: list[Evidence] = []
        for match in matches:
            grounded.append(
                Evidence(
                    document_id=document.document_id,
                    chunk_id="",
                    section_id=section_id,
                    page_number=match.page_number,
                    exact_quote=match.page_slice,
                    start_offset=match.start_offset,
                    end_offset=match.end_offset,
                    citation_match=CitationMatchStatus.EXACT,
                )
            )
        return grounded

    if citation_is_absence_commentary(quote):
        return []

    return [
        Evidence(
            document_id=document.document_id,
            chunk_id="",
            section_id=section_id,
            page_number=page_number,
            exact_quote=quote,
            start_offset=0,
            end_offset=max(len(quote), 1),
            citation_match=CitationMatchStatus.UNCHECKED,
        )
    ]


def _ground_list(document: Document, drafts: list[EvidenceQuote]) -> list[Evidence]:
    grounded: list[Evidence] = []
    for draft in drafts:
        grounded.extend(ground_quote(document, draft))
    return grounded


def finding_from_review_draft(draft: FindingReview, document: Document) -> Finding:
    evidence = _ground_list(document, draft.evidence)
    related = _ground_list(document, draft.related_evidence)
    conflicting = _ground_list(document, draft.conflicting_evidence)
    primary_rule_id = draft.rule_id.strip()
    rule_ids = list(
        dict.fromkeys(
            [*([primary_rule_id] if primary_rule_id else []), *draft.rule_ids]
        )
    )
    assessments = [
        CriterionAssessment(
            rule_id=item.rule_id,
            criterion_index=item.criterion_index,
            criterion_text=item.criterion_text,
            evaluation_status=item.evaluation_status,
            explanation=item.explanation,
            supporting_evidence=_ground_list(document, item.supporting_evidence),
            missing_information=list(item.missing_information),
        )
        for item in draft.criterion_assessments
    ]
    calculations = [
        CalculationRecord(
            operation=record.operation,
            input_values={item.name: item.value for item in record.input_values},
            result=record.result,
            unit=record.unit,
            currency=record.currency,
            supporting_evidence=_ground_list(document, record.supporting_evidence),
        )
        for record in draft.calculation_records
    ]
    missing = list(draft.missing_information)
    question = (draft.human_review_question or "").strip()
    if question and question not in missing:
        missing.append(question)
    return Finding(
        finding_id=draft.finding_id.strip(),
        task_id="review",
        agent_role=None,
        rule_id=primary_rule_id,
        rule_ids=rule_ids,
        title=draft.title,
        observation=draft.observation,
        status=draft.status,
        severity=draft.severity,
        confidence=draft.confidence,
        reasoning=draft.reasoning,
        evidence=evidence,
        related_evidence=related,
        conflicting_evidence=conflicting,
        missing_information=missing,
        alternative_interpretations=list(draft.alternative_interpretations),
        recommended_action=draft.recommended_action,
        affected_parties=list(draft.affected_parties),
        company_policy_ids=list(draft.company_policy_ids),
        criterion_assessments=assessments,
        calculation_records=calculations,
        consequences=draft.consequences,
        verification_status=draft.verification_status,
    )


def _issue_key(finding: Finding) -> str:
    related = [rule_id for rule_id in (finding.rule_ids or [finding.rule_id]) if rule_id]
    rules = ",".join(sorted(set(related)))
    title = re.sub(r"\s+", " ", finding.title.strip().lower())
    return f"{rules}|{title}"


def deduplicate_findings(findings: list[Finding]) -> list[Finding]:
    """Merge repeated findings that describe the same underlying issue."""
    by_id: dict[str, Finding] = {}
    by_issue: dict[str, str] = {}
    order: list[str] = []
    for finding in findings:
        issue = _issue_key(finding)
        existing_id = finding.finding_id if finding.finding_id in by_id else by_issue.get(issue)
        if existing_id is None:
            by_id[finding.finding_id] = finding
            by_issue[issue] = finding.finding_id
            order.append(finding.finding_id)
            continue
        current = by_id[existing_id]
        merged_rules = list(
            dict.fromkeys(
                [
                    rule_id
                    for rule_id in [*current.rule_ids, *finding.rule_ids, finding.rule_id]
                    if rule_id
                ]
            )
        )
        evidence = list(current.evidence)
        seen_quotes = {(e.page_number, e.start_offset, e.end_offset, e.exact_quote) for e in evidence}
        for item in finding.evidence:
            key = (item.page_number, item.start_offset, item.end_offset, item.exact_quote)
            if key not in seen_quotes:
                evidence.append(item)
                seen_quotes.add(key)
        by_id[existing_id] = current.model_copy(
            update={
                "rule_ids": merged_rules,
                "evidence": evidence,
                "related_evidence": [*current.related_evidence, *finding.related_evidence],
                "conflicting_evidence": [
                    *current.conflicting_evidence,
                    *finding.conflicting_evidence,
                ],
            }
        )
    return [by_id[fid] for fid in order]


def classification_from_draft(
    draft: ClassificationReview | None,
    document: Document,
) -> ContractClassification | None:
    if draft is None:
        return None
    return ContractClassification(
        primary_type=draft.primary_type,
        secondary_types=list(draft.secondary_types),
        confidence=draft.confidence,
        explanation=draft.explanation,
        evidence=_ground_list(document, draft.evidence),
    )


def applicability_from_drafts(
    drafts: list[RuleAssignmentReview],
    document: Document,
) -> list[RuleAssignment]:
    results: list[RuleAssignment] = []
    seen: set[str] = set()
    for draft in drafts:
        if draft.rule_id in seen:
            continue
        seen.add(draft.rule_id)
        results.append(
            RuleAssignment(
                rule_id=draft.rule_id,
                applicable=draft.applicable,
                applicability_reason=draft.applicability_reason,
                supporting_evidence=_ground_list(document, draft.supporting_evidence),
            )
        )
    return results


def outcomes_from_drafts(drafts: list, findings: list[Finding]) -> list[RuleOutcome]:
    by_rule: dict[str, list[str]] = {}
    for finding in findings:
        related = [rule_id for rule_id in (finding.rule_ids or [finding.rule_id]) if rule_id]
        for rule_id in related:
            by_rule.setdefault(rule_id, []).append(finding.finding_id)
    results: list[RuleOutcome] = []
    seen: set[str] = set()
    for draft in drafts:
        if draft.rule_id in seen:
            continue
        seen.add(draft.rule_id)
        finding_ids = list(draft.finding_ids) or by_rule.get(draft.rule_id, [])
        results.append(
            RuleOutcome(
                rule_id=draft.rule_id,
                classification=draft.classification,
                finding_ids=finding_ids,
                notes=draft.notes,
            )
        )
    return results


def verification_from_drafts(
    drafts: list[VerificationResultReview],
    document: Document,
) -> list[VerificationResult]:
    results: list[VerificationResult] = []
    for draft in drafts:
        results.append(
            VerificationResult(
                finding_id=draft.finding_id,
                verdict=draft.verdict,
                explanation=draft.explanation,
                additional_evidence=_ground_list(document, draft.additional_evidence),
            )
        )
    return results


def coverage_gaps(
    *,
    applicability: list[RuleAssignment],
    outcomes: list[RuleOutcome],
) -> list[str]:
    gaps: list[str] = []
    assigned = {item.rule_id for item in applicability}
    completed = {item.rule_id for item in outcomes}
    for rule_id in sorted(registry.ALL_GENERAL_RULE_IDS):
        if rule_id not in assigned:
            gaps.append(f"missing applicability for {rule_id}")
        if rule_id not in completed:
            gaps.append(f"missing outcome for {rule_id}")
    for item in applicability:
        if item.rule_id in registry.MANDATORY_RULE_IDS and not item.applicable:
            gaps.append(f"mandatory rule {item.rule_id} marked not applicable")
    for item in outcomes:
        if item.rule_id in registry.MANDATORY_RULE_IDS and item.classification == FindingStatus.NOT_APPLICABLE:
            gaps.append(f"mandatory rule {item.rule_id} outcome is NOT_APPLICABLE")
    return gaps


def materialize_review(
    draft: StructuredReview,
    document: Document,
) -> dict[str, Any]:
    findings = deduplicate_findings(
        [finding_from_review_draft(item, document) for item in draft.findings]
    )
    applicability = applicability_from_drafts(draft.rule_applicability, document)
    outcomes = outcomes_from_drafts(draft.rule_outcomes, findings)
    verification = verification_from_drafts(draft.verification_results, document)
    findings = _mirror_canonical_verification(findings, verification)
    classification = classification_from_draft(draft.classification, document)
    return {
        "findings": findings,
        "classification": classification,
        "rule_applicability": applicability,
        "rule_outcomes": outcomes,
        "verification_results": verification,
        "coverage_gaps": coverage_gaps(applicability=applicability, outcomes=outcomes),
    }


def _mirror_canonical_verification(
    findings: list[Finding],
    verification: list[VerificationResult],
) -> list[Finding]:
    """Copy the canonical verification verdict onto the finding compatibility field."""
    by_id = {item.finding_id: item for item in verification}
    mirrored: list[Finding] = []
    for finding in findings:
        verdict = current_semantic_verification(finding, by_id)
        if verdict != finding.verification_status:
            mirrored.append(finding.model_copy(update={"verification_status": verdict}))
        else:
            mirrored.append(finding)
    return mirrored
