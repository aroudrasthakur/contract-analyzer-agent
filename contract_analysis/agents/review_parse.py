"""Parse and normalize one structured review response."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from contract_analysis.agents.review_schemas import (
    ClassificationDraft,
    EvidenceQuoteDraft,
    FindingReviewDraft,
    ReviewDraft,
    RuleAssignmentDraft,
    VerificationResultDraft,
)
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    CalculationRecord,
    CitationMatchStatus,
    Confidence,
    ContractClassification,
    ContractType,
    CriterionAssessment,
    Document,
    Evidence,
    Finding,
    FindingStatus,
    RuleAssignment,
    RuleOutcome,
    Severity,
    VerificationResult,
)
from contract_analysis.ingestion.lookup import (
    citation_is_absence_commentary,
    find_quote_matches,
    recover_citation_matches,
    strip_presentation_markers,
)
from contract_analysis.rules.registry import ALL_GENERAL_RULE_IDS, MANDATORY_RULE_IDS

_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)
_MISSING_LANGUAGE = re.compile(
    r"\b(?:missing|not found|not present|absent|no (?:such )?language|"
    r"cannot find|unable to locate|does not contain)\b",
    re.IGNORECASE,
)


def extract_json_object(content: str) -> dict[str, Any] | None:
    text = (content or "").strip()
    if not text:
        return None
    fenced = _JSON_FENCE.search(text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


_ENUM_FIELDS = frozenset(
    {
        "status",
        "severity",
        "confidence",
        "classification",
        "verdict",
        "verification_status",
        "primary_type",
        "review_status",
    }
)


_STATUS_ALIASES = {
    "PASS": "CLEAR",
    "PASSED": "CLEAR",
    "OK": "CLEAR",
    "FAIL": "RISK_IDENTIFIED",
    "FAILED": "RISK_IDENTIFIED",
    "RISK": "RISK_IDENTIFIED",
}


def _normalize_enum_value(value: Any) -> Any:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return value
        upper = stripped.upper()
        return _STATUS_ALIASES.get(upper, upper)
    return value


def _as_record_list(value: Any, *, id_field: str) -> Any:
    if isinstance(value, list):
        return value
    if not isinstance(value, dict):
        return value
    rows = []
    for key, item in value.items():
        if isinstance(item, dict):
            row = dict(item)
            row.setdefault(id_field, key)
            rows.append(row)
        elif isinstance(item, bool) and id_field == "rule_id":
            rows.append({"rule_id": key, "applicable": item})
        else:
            rows.append({id_field: key, "classification": item, "outcome": item, "applicable": item})
    return rows


def _normalize_finding_payload(item: Any) -> Any:
    if not isinstance(item, dict):
        return item
    normalized = dict(item)
    if not normalized.get("status"):
        normalized["status"] = (
            normalized.get("finding_status")
            or normalized.get("classification")
            or normalized.get("outcome")
        )
    summary = (
        normalized.get("summary")
        or normalized.get("explanation")
        or normalized.get("text")
    )
    if not str(normalized.get("observation") or "").strip() and isinstance(summary, str):
        normalized["observation"] = summary
    if not str(normalized.get("reasoning") or "").strip() and isinstance(summary, str):
        normalized["reasoning"] = summary
    evidence = normalized.get("evidence")
    if isinstance(evidence, str) and evidence.strip():
        normalized["evidence"] = [{"exact_quote": evidence}]
    elif isinstance(evidence, list):
        coerced = []
        for item in evidence:
            if isinstance(item, str) and item.strip():
                coerced.append({"exact_quote": item})
            else:
                coerced.append(item)
        normalized["evidence"] = coerced
    evidence = normalized.get("evidence")
    if not evidence and isinstance(normalized.get("text"), str) and normalized.get("text").strip():
        quote = {
            "exact_quote": normalized.get("text"),
            "page_number": normalized.get("page") or normalized.get("page_number") or 1,
            "section_id": str(normalized.get("section") or normalized.get("section_id") or ""),
        }
        normalized["evidence"] = [quote]
    if not str(normalized.get("title") or "").strip():
        normalized["title"] = str(normalized.get("rule_id") or normalized.get("finding_id") or "Review finding")
    if not str(normalized.get("observation") or "").strip():
        normalized["observation"] = str(normalized.get("title") or "Review finding")
    if normalized.get("confidence") is None:
        normalized["confidence"] = "LOW"
    if not normalized.get("severity"):
        normalized["severity"] = "NONE"
    for key in _ENUM_FIELDS:
        if key in normalized:
            normalized[key] = _normalize_enum_value(normalized[key])
    return normalized


def normalize_review_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Coerce common model enum casing and aliases before schema validation."""
    normalized = dict(payload)
    classification = normalized.get("classification")
    if isinstance(classification, dict):
        class_payload = dict(classification)
        if not class_payload.get("primary_type") and class_payload.get("type"):
            class_payload["primary_type"] = class_payload.get("type")
        if class_payload.get("confidence") is None:
            class_payload["confidence"] = "LOW"
        for key in ("primary_type", "confidence"):
            if key in class_payload:
                class_payload[key] = _normalize_enum_value(class_payload[key])
        secondary = class_payload.get("secondary_types")
        if isinstance(secondary, list):
            class_payload["secondary_types"] = [
                _normalize_enum_value(item) for item in secondary
            ]
        normalized["classification"] = class_payload
    findings = _as_record_list(normalized.get("findings"), id_field="finding_id")
    if isinstance(findings, list):
        normalized["findings"] = [_normalize_finding_payload(item) for item in findings]
    for collection, id_field, aliases, fields in (
        ("rule_applicability", "rule_id", {}, ()),
        ("rule_outcomes", "rule_id", {"outcome": "classification"}, ("classification",)),
        (
            "verification_results",
            "finding_id",
            {
                "verification_verdict": "verdict",
                "verification_details": "explanation",
            },
            ("verdict",),
        ),
    ):
        rows = _as_record_list(normalized.get(collection), id_field=id_field)
        if not isinstance(rows, list):
            continue
        updated = []
        for row in rows:
            if not isinstance(row, dict):
                updated.append(row)
                continue
            item = dict(row)
            for source, target in aliases.items():
                if not item.get(target) and item.get(source) is not None:
                    item[target] = item.get(source)
            if collection == "rule_applicability" and "applicable" not in item:
                flag = item.get("is_applicable")
                if flag is None:
                    flag = item.get("applies")
                if isinstance(flag, bool):
                    item["applicable"] = flag
                elif isinstance(flag, str):
                    item["applicable"] = flag.strip().lower() in {"true", "yes", "applicable", "1"}
                else:
                    item["applicable"] = True
            for field in fields:
                if field in item:
                    item[field] = _normalize_enum_value(item[field])
            if collection == "verification_results":
                verdict = str(item.get("verdict") or "").upper()
                if verdict in {"NOT_APPLICABLE", "N/A", "NA", "PASS", "CLEAR"}:
                    item["verdict"] = "SUPPORTED"
            updated.append(item)
        normalized[collection] = updated
    questions = normalized.get("human_review_questions")
    if isinstance(questions, list):
        flattened: list[str] = []
        for item in questions:
            if isinstance(item, str) and item.strip():
                flattened.append(item)
            elif isinstance(item, dict):
                text = item.get("question") or item.get("text") or item.get("prompt")
                if isinstance(text, str) and text.strip():
                    flattened.append(text)
        normalized["human_review_questions"] = flattened
    if "review_status" in normalized and isinstance(normalized["review_status"], str):
        normalized["review_status"] = normalized["review_status"].strip().lower()
    return normalized


def parse_review_draft(content: str) -> tuple[ReviewDraft | None, str | None]:
    payload = extract_json_object(content)
    if payload is None:
        return None, "structured review output was not valid JSON"
    try:
        return ReviewDraft.model_validate(normalize_review_payload(payload)), None
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        msg = first.get("msg", str(exc))
        detail = f"{loc}: {msg}" if loc else str(msg)
        return None, f"structured review output failed schema validation: {detail}"


def _page_text(document: Document, page_number: int) -> str | None:
    if page_number < 1 or page_number > document.page_count:
        return None
    return document.pages[page_number - 1].text


def ground_quote(
    document: Document,
    draft: EvidenceQuoteDraft,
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
    page_text = _page_text(document, page_number)
    start = draft.start_offset
    end = draft.end_offset
    if (
        page_text is not None
        and start is not None
        and end is not None
        and 0 <= start < end <= len(page_text)
        and page_text[start:end] == quote
    ):
        return [
            Evidence(
                document_id=document.document_id,
                chunk_id=draft.chunk_id,
                section_id=draft.section_id,
                page_number=page_number,
                exact_quote=quote,
                start_offset=start,
                end_offset=end,
                citation_match=CitationMatchStatus.EXACT,
            )
        ]

    matches = recover_citation_matches(document, quote, page_number=page_number)
    if matches:
        grounded: list[Evidence] = []
        for match in matches:
            grounded.append(
                Evidence(
                    document_id=document.document_id,
                    chunk_id=draft.chunk_id,
                    section_id=draft.section_id,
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

    # Keep the agent's quotation. Placeholder offsets satisfy Evidence
    # internal consistency; citation validation decides match status.
    return [
        Evidence(
            document_id=document.document_id,
            chunk_id=draft.chunk_id,
            section_id=draft.section_id,
            page_number=page_number,
            exact_quote=quote,
            start_offset=0,
            end_offset=max(len(quote), 1),
            citation_match=CitationMatchStatus.UNCHECKED,
        )
    ]


def _ground_list(document: Document, drafts: list[EvidenceQuoteDraft]) -> list[Evidence]:
    grounded: list[Evidence] = []
    for draft in drafts:
        grounded.extend(ground_quote(document, draft))
    return grounded


def _stable_finding_id(draft: FindingReviewDraft) -> str:
    supplied = (draft.finding_id or "").strip()
    if supplied:
        return supplied
    issue = (draft.issue_id or "").strip()
    if issue:
        return stable_id("finding", issue)
    rules = sorted({draft.rule_id, *draft.rule_ids})
    return stable_id("finding", "review", ",".join(rules), draft.title.strip().lower())


def _coerce_severity(status: FindingStatus, severity: Severity) -> Severity:
    if status == FindingStatus.RISK_IDENTIFIED and severity == Severity.NONE:
        return Severity.MEDIUM
    if status in (FindingStatus.CLEAR, FindingStatus.NOT_APPLICABLE, FindingStatus.MISSING):
        if severity not in (Severity.NONE, Severity.LOW):
            return Severity.LOW
    return severity


def finding_from_review_draft(draft: FindingReviewDraft, document: Document) -> Finding:
    evidence = _ground_list(document, draft.evidence)
    related = _ground_list(document, draft.related_evidence)
    conflicting = _ground_list(document, draft.conflicting_evidence)
    status = draft.status
    severity = _coerce_severity(status, draft.severity)
    rule_ids = list(dict.fromkeys([draft.rule_id, *draft.rule_ids]))
    reasoning = draft.reasoning or draft.observation
    if status == FindingStatus.RISK_IDENTIFIED and not evidence:
        status = FindingStatus.UNVERIFIED
        reasoning = (
            f"{reasoning.rstrip()} High-severity or risk conclusions without grounded "
            "evidence remain unverified."
        ).strip()
    if draft.rule_id in MANDATORY_RULE_IDS and status == FindingStatus.NOT_APPLICABLE:
        status = FindingStatus.UNVERIFIED
        severity = Severity.LOW if severity == Severity.NONE else severity
        reasoning = (
            f"{reasoning.rstrip()} Mandatory rule {draft.rule_id} cannot be NOT_APPLICABLE."
        ).strip()
    assessments: list[CriterionAssessment] = []
    for item in draft.criterion_assessments:
        try:
            assessments.append(CriterionAssessment.model_validate(item))
        except Exception:
            continue
    calculations: list[CalculationRecord] = []
    for record in draft.calculation_records:
        calculations.append(
            CalculationRecord(
                operation=record.operation,
                input_values=dict(record.input_values),
                result=record.result,
                unit=record.unit,
                currency=record.currency,
                supporting_evidence=_ground_list(document, record.supporting_evidence),
            )
        )
    missing = list(draft.missing_information)
    if draft.human_review_question.strip():
        question = draft.human_review_question.strip()
        if question not in missing:
            missing.append(question)
    return Finding(
        finding_id=_stable_finding_id(draft),
        task_id=draft.task_id or "review",
        agent_role=None,
        rule_id=draft.rule_id,
        rule_ids=rule_ids,
        title=draft.title,
        observation=draft.observation,
        status=status,
        severity=severity,
        confidence=draft.confidence,
        reasoning=reasoning,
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
    rules = ",".join(sorted(set(finding.rule_ids or [finding.rule_id])))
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
        merged_rules = list(dict.fromkeys([*current.rule_ids, *finding.rule_ids, finding.rule_id]))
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


def _contract_type(value: str) -> ContractType:
    try:
        return ContractType(value)
    except ValueError:
        return ContractType.UNKNOWN


def _confidence(value: str) -> Confidence:
    try:
        return Confidence(value)
    except ValueError:
        return Confidence.LOW


def classification_from_draft(
    draft: ClassificationDraft | None,
    document: Document,
) -> ContractClassification | None:
    if draft is None:
        return None
    return ContractClassification(
        primary_type=_contract_type(draft.primary_type),
        secondary_types=[_contract_type(item) for item in draft.secondary_types],
        confidence=_confidence(draft.confidence),
        explanation=draft.explanation or "Classification produced during contract review.",
        evidence=_ground_list(document, draft.evidence),
    )


def _reason_is_missing_language_only(reason: str) -> bool:
    text = (reason or "").strip()
    if not text:
        return True
    return bool(_MISSING_LANGUAGE.search(text)) and "scope" not in text.lower()


def applicability_from_drafts(
    drafts: list[RuleAssignmentDraft],
    document: Document,
) -> list[RuleAssignment]:
    results: list[RuleAssignment] = []
    seen: set[str] = set()
    for draft in drafts:
        if draft.rule_id in seen:
            continue
        seen.add(draft.rule_id)
        applicable = draft.applicable
        reason = draft.applicability_reason or (
            "Applicable." if applicable else "Marked not applicable."
        )
        if draft.rule_id in MANDATORY_RULE_IDS and not applicable:
            applicable = True
            reason = (
                f"{reason.rstrip()} Mandatory rule {draft.rule_id} cannot be not applicable."
            ).strip()
        elif (not applicable) and _reason_is_missing_language_only(reason):
            applicable = True
            reason = (
                f"{reason.rstrip()} Missing language is not sufficient justification "
                "for NOT_APPLICABLE."
            ).strip()
        results.append(
            RuleAssignment(
                rule_id=draft.rule_id,
                applicable=applicable,
                applicability_reason=reason,
                supporting_evidence=_ground_list(document, draft.supporting_evidence),
            )
        )
    return results


def outcomes_from_drafts(drafts: list, findings: list[Finding]) -> list[RuleOutcome]:
    by_rule: dict[str, list[str]] = {}
    for finding in findings:
        for rule_id in finding.rule_ids or [finding.rule_id]:
            by_rule.setdefault(rule_id, []).append(finding.finding_id)
    results: list[RuleOutcome] = []
    seen: set[str] = set()
    for draft in drafts:
        if draft.rule_id in seen:
            continue
        seen.add(draft.rule_id)
        classification = draft.classification
        notes = draft.notes
        if draft.rule_id in MANDATORY_RULE_IDS and classification == FindingStatus.NOT_APPLICABLE:
            classification = FindingStatus.UNVERIFIED
            notes = (
                f"{notes.rstrip()} Mandatory rule {draft.rule_id} cannot be NOT_APPLICABLE."
            ).strip()
        finding_ids = list(draft.finding_ids) or by_rule.get(draft.rule_id, [])
        results.append(
            RuleOutcome(
                rule_id=draft.rule_id,
                classification=classification,
                finding_ids=finding_ids,
                notes=notes,
            )
        )
    return results


def verification_from_drafts(
    drafts: list[VerificationResultDraft],
    document: Document,
) -> list[VerificationResult]:
    results: list[VerificationResult] = []
    for draft in drafts:
        results.append(
            VerificationResult(
                finding_id=draft.finding_id,
                verdict=draft.verdict,
                explanation=draft.explanation or draft.verdict.value,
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
    for rule_id in sorted(ALL_GENERAL_RULE_IDS):
        if rule_id not in assigned:
            gaps.append(f"missing applicability for {rule_id}")
        if rule_id not in completed:
            gaps.append(f"missing outcome for {rule_id}")
    for item in applicability:
        if item.rule_id in MANDATORY_RULE_IDS and not item.applicable:
            gaps.append(f"mandatory rule {item.rule_id} marked not applicable")
    for item in outcomes:
        if item.rule_id in MANDATORY_RULE_IDS and item.classification == FindingStatus.NOT_APPLICABLE:
            gaps.append(f"mandatory rule {item.rule_id} outcome is NOT_APPLICABLE")
    return gaps


def materialize_review(
    draft: ReviewDraft,
    document: Document,
) -> dict[str, Any]:
    findings = deduplicate_findings(
        [finding_from_review_draft(item, document) for item in draft.findings]
    )
    applicability = applicability_from_drafts(draft.rule_applicability, document)
    outcomes = outcomes_from_drafts(draft.rule_outcomes, findings)
    verification = verification_from_drafts(draft.verification_results, document)
    classification = classification_from_draft(draft.classification, document)
    return {
        "findings": findings,
        "classification": classification,
        "rule_applicability": applicability,
        "rule_outcomes": outcomes,
        "verification_results": verification,
        "coverage_gaps": coverage_gaps(applicability=applicability, outcomes=outcomes),
    }
