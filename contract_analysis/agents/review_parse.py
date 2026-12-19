"""Parse and validate structured review responses."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import ValidationError

from contract_analysis.agents.provider_schema import RESPONSE_MODELS, normalize_wire_payload
from contract_analysis.agents.review_schemas import (
    CriterionAssessmentDraft,
    FindingDraft,
    InvestigationResponse,
    ReviewResponse,
    TargetedReviewResponse,
)
from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    Applicability,
    AssessmentStatus,
    CitationMatchStatus,
    Confidence,
    ContractClassification,
    ContractType,
    CoverageState,
    CriterionAssessment,
    CriterionEvaluationStatus,
    Document,
    Evidence,
    Finding,
    FindingSource,
    FindingStatus,
    Materiality,
    RuleAssignment,
    RuleOutcome,
    Severity,
    Verdict,
    VerificationResult,
    VerifiedEvidence,
)
from contract_analysis.ingestion.lookup import find_quote_matches, locate_quote_offsets
from contract_analysis.rules.loader import criterion_index, expected_criterion_ids
from contract_analysis.rules.registry import ALL_GENERAL_RULE_IDS, MANDATORY_RULE_IDS

_JSON_FENCE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL)


def extract_json_object(content: str) -> dict[str, Any] | None:
    text = (content or "").strip()
    if not text:
        return None
    fence = _JSON_FENCE.search(text)
    if fence:
        text = fence.group(1)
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


def parse_structured_response(
    content: str,
    *,
    schema_name: str,
) -> tuple[ReviewResponse | TargetedReviewResponse | InvestigationResponse | None, str | None]:
    payload = extract_json_object(content)
    if payload is None:
        return None, "response is not valid JSON"
    if schema_name not in RESPONSE_MODELS:
        return None, "unknown response schema"
    try:
        normalized = normalize_wire_payload(schema_name, payload)
        return RESPONSE_MODELS[schema_name].model_validate(normalized), None
    except ValidationError as exc:
        # Include field paths and error types, never provider payload values.
        errors = exc.errors(include_input=False, include_context=False, include_url=False)
        details = [
            f"{'.'.join(str(part) for part in item['loc']) or 'response'}: {item['msg']}"
            for item in errors[:20]
        ]
        if len(errors) > 20:
            details.append(f"{len(errors) - 20} additional validation errors")
        return None, "\n".join(details)
    except ValueError:
        return None, "invalid calculation input_values: expected unique string key/value pairs"


def parse_review_draft(content: str) -> tuple[ReviewResponse | None, str | None]:
    parsed, error = parse_structured_response(content, schema_name="ReviewResponse")
    if isinstance(parsed, ReviewResponse):
        return parsed, None
    return None, error


def evidence_id_for(
    document: Document,
    *,
    page_number: int,
    start_offset: int,
    end_offset: int,
    exact_quote: str,
) -> str:
    return stable_id(
        "ev",
        document.document_id,
        str(page_number),
        str(start_offset),
        str(end_offset),
        exact_quote,
    )


def resolve_shared_evidence(
    document: Document,
    entries: list[Any],
) -> tuple[dict[str, VerifiedEvidence], dict[str, Evidence], list[str]]:
    verified: dict[str, VerifiedEvidence] = {}
    grounded: dict[str, Evidence] = {}
    errors: list[str] = []
    pages = {page.page_number: page for page in document.pages}
    for entry in entries:
        local_ref = entry.local_evidence_ref
        page = pages.get(entry.page_number)
        if page is None:
            errors.append(f"{local_ref}: page {entry.page_number} does not exist")
            continue
        quote = entry.exact_quote
        start = entry.start_offset
        end = entry.end_offset
        if start is not None and end is not None:
            if start < 0 or end > len(page.text) or end <= start or page.text[start:end] != quote:
                located = locate_quote_offsets(document, page_number=entry.page_number, exact_quote=quote)
                if located is None:
                    errors.append(f"{local_ref}: quotation was not found on page {entry.page_number}")
                    continue
                start, end = located
                quote = page.text[start:end]
        else:
            matches = find_quote_matches(document, quote, page_number=entry.page_number)
            if len(matches) != 1:
                errors.append(
                    f"{local_ref}: quotation location is unresolved on page {entry.page_number}"
                )
                continue
            start, end = matches[0].start_offset, matches[0].end_offset
            quote = matches[0].page_slice
        eid = evidence_id_for(
            document,
            page_number=entry.page_number,
            start_offset=start,
            end_offset=end,
            exact_quote=quote,
        )
        verified[local_ref] = VerifiedEvidence(
            evidence_id=eid,
            document_id=document.document_id,
            page_number=entry.page_number,
            start_offset=start,
            end_offset=end,
            exact_quote=quote,
            section_label=entry.section_label,
            citation_verified=True,
        )
        grounded[local_ref] = Evidence(
            document_id=document.document_id,
            section_id=entry.section_label or "",
            page_number=entry.page_number,
            exact_quote=quote,
            start_offset=start,
            end_offset=end,
            citation_match=CitationMatchStatus.EXACT,
        )
    return verified, grounded, errors


def _map_refs(
    refs: list[str],
    grounded: dict[str, Evidence],
    existing: dict[str, VerifiedEvidence] | None = None,
) -> tuple[list[Evidence], list[str]]:
    evidence: list[Evidence] = []
    missing: list[str] = []
    existing = existing or {}
    for ref in refs:
        if ref in grounded:
            evidence.append(grounded[ref])
            continue
        if ref in existing:
            item = existing[ref]
            evidence.append(
                Evidence(
                    document_id=item.document_id,
                    section_id=item.section_label or "",
                    page_number=item.page_number,
                    exact_quote=item.exact_quote,
                    start_offset=item.start_offset,
                    end_offset=item.end_offset,
                    citation_match=CitationMatchStatus.EXACT,
                )
            )
            continue
        missing.append(ref)
    return evidence, missing


def _evaluation_status(draft: CriterionAssessmentDraft) -> CriterionEvaluationStatus:
    if draft.proposed_outcome == FindingStatus.CLEAR:
        return CriterionEvaluationStatus.SATISFIED
    if draft.proposed_outcome == FindingStatus.NOT_APPLICABLE:
        return CriterionEvaluationStatus.NOT_APPLICABLE
    if draft.proposed_outcome == FindingStatus.UNVERIFIED:
        return CriterionEvaluationStatus.INSUFFICIENT_EVIDENCE
    if draft.assessment_status == AssessmentStatus.NOT_EXAMINED:
        return CriterionEvaluationStatus.UNKNOWN
    return CriterionEvaluationStatus.NOT_SATISFIED


def materialize_criterion(
    draft: CriterionAssessmentDraft,
    grounded: dict[str, Evidence],
    existing: dict[str, VerifiedEvidence] | None = None,
) -> tuple[CriterionAssessment | None, list[str]]:
    index = criterion_index()
    if draft.criterion_id not in index:
        return None, [f"invalid criterion_id {draft.criterion_id}"]
    rule_id, description = index[draft.criterion_id]
    if draft.rule_id != rule_id:
        return None, [f"{draft.criterion_id} does not belong to {draft.rule_id}"]
    if draft.rule_id not in ALL_GENERAL_RULE_IDS:
        return None, [f"invalid rule_id {draft.rule_id}"]
    evidence, missing = _map_refs(draft.evidence_refs, grounded, existing)
    errors = [f"{draft.criterion_id}: unknown evidence ref {ref}" for ref in missing]
    evidence_ids = []
    existing = existing or {}
    for ref in draft.evidence_refs:
        if ref in existing:
            evidence_ids.append(existing[ref].evidence_id)
        else:
            for item in existing.values():
                if item.evidence_id == ref:
                    evidence_ids.append(item.evidence_id)
                    break
    assessment = CriterionAssessment(
        rule_id=draft.rule_id,
        criterion_id=draft.criterion_id,
        criterion_text=description,
        evaluation_status=_evaluation_status(draft),
        explanation=draft.reasoning,
        supporting_evidence=evidence,
        missing_information=[draft.missing_information] if draft.missing_information else [],
        applicability=draft.applicability,
        assessment_status=draft.assessment_status,
        proposed_outcome=draft.proposed_outcome,
        reasoning=draft.reasoning,
        evidence_ids=evidence_ids,
        materiality=draft.materiality or Materiality.UNKNOWN,
        materiality_justification=draft.materiality_justification,
        severity=draft.severity,
        severity_justification=draft.severity_justification,
        coverage_state=(CoverageState.VALIDATION_FAILED if errors else
                        CoverageState.ASSESSED if draft.assessment_status == AssessmentStatus.ASSESSED
                        else CoverageState.NOT_EXAMINED),
    )
    if draft.applicability == Applicability.NOT_APPLICABLE and draft.rule_id in MANDATORY_RULE_IDS:
        # Individual conditional criteria may still be inapplicable; rule-level ban is checked later.
        pass
    return assessment, errors


def materialize_finding(
    draft: FindingDraft,
    document: Document,
    grounded: dict[str, Evidence],
    existing: dict[str, VerifiedEvidence] | None = None,
) -> tuple[Finding | None, list[str]]:
    for rule_id in draft.related_rule_ids:
        if rule_id not in ALL_GENERAL_RULE_IDS:
            return None, [f"finding cites nonexistent rule ID {rule_id}"]
    evidence, missing = _map_refs(draft.evidence_refs, grounded, existing)
    related, related_missing = _map_refs(draft.related_evidence_refs, grounded, existing)
    conflicting, conflicting_missing = _map_refs(draft.conflicting_evidence_refs, grounded, existing)
    errors = [
        f"{draft.local_finding_reference}: unknown evidence ref {ref}"
        for ref in [*missing, *related_missing, *conflicting_missing]
    ]
    status = FindingStatus.RISK_IDENTIFIED
    if draft.finding_type.upper() in FindingStatus.__members__:
        status = FindingStatus(draft.finding_type.upper())
    elif "ambig" in draft.finding_type.lower():
        status = FindingStatus.AMBIGUOUS
    elif "missing" in draft.finding_type.lower():
        status = FindingStatus.MISSING
    if status == FindingStatus.RISK_IDENTIFIED and not evidence:
        status = FindingStatus.UNVERIFIED
    severity = draft.proposed_severity
    if status in {FindingStatus.CLEAR, FindingStatus.NOT_APPLICABLE}:
        severity = Severity.NONE
    finding_id = canonical_finding_id(
        document.document_id,
        rule_ids=list(draft.related_rule_ids),
        criterion_ids=list(draft.related_criterion_ids),
        status=status.value,
        title=draft.title,
        observation=draft.description,
        missing_information=list(draft.missing_information),
        evidence=[*evidence, *related, *conflicting],
    )
    rule_id = draft.related_rule_ids[0] if draft.related_rule_ids else "OPEN"
    try:
        finding = Finding(
            finding_id=finding_id,
            rule_id=rule_id,
            rule_ids=list(draft.related_rule_ids),
            title=draft.title,
            observation=draft.description,
            status=status,
            severity=severity,
            reasoning=draft.description,
            evidence=evidence,
            related_evidence=related,
            conflicting_evidence=conflicting,
            calculation_records=list(draft.calculation_records),
            company_policy_ids=list(draft.company_policy_ids),
            missing_information=list(draft.missing_information),
            alternative_interpretations=[item.interpretation for item in draft.interpretation_candidates],
            recommended_action=draft.suggested_resolution,
            consequences=draft.contractual_consequences,
            finding_source=draft.finding_source,
            materiality=draft.materiality,
            materiality_justification=draft.materiality_justification,
            related_criterion_ids=list(draft.related_criterion_ids),
            local_finding_reference=draft.local_finding_reference,
            confidence=Confidence.MEDIUM,
            verification_status=None,
            semantic_support_verdict=draft.semantic_support_verdict,
            semantic_support_reason=draft.semantic_support_reason if not errors else "",
        )
    except Exception as exc:  # noqa: BLE001
        return None, [str(exc)]
    return finding, errors


def canonical_finding_id(
    document_id: str,
    *,
    rule_ids: list[str],
    criterion_ids: list[str],
    status: str,
    title: str,
    observation: str,
    missing_information: list[str] | None = None,
    evidence: list[Evidence] | None = None,
) -> str:
    artifact = _artifact_name(" ".join([title, *(missing_information or [])]))
    # A named missing artifact is one issue even if multiple rules noticed it.
    if artifact and status == FindingStatus.MISSING.value:
        return stable_id("finding", document_id, "missing-artifact", artifact)
    spans = sorted({(ev.page_number, ev.start_offset, ev.end_offset) for ev in evidence or []})
    # A criterion may identify many distinct issues. Include subject and source
    # location rather than conflating every issue under the same criterion.
    subject = " ".join(re.findall(r"[a-z0-9]+", title.lower()))
    return stable_id("finding", document_id, ",".join(sorted(rule_ids or ["OPEN"])),
                     ",".join(sorted(criterion_ids)), status, subject, str(spans))


_ARTIFACT = re.compile(r"\b(exhibit|schedule|appendix|annex|attachment)\s+([a-z]\b|[0-9]+[a-z]?\b|[ivxlcdm]+\b)", re.I)


def _artifact_name(text: str) -> str:
    match = _ARTIFACT.search(text)
    return " ".join(match.groups()).lower() if match else ""


def semantic_verdict(finding: Finding, document: Document | None = None) -> tuple[Verdict, str]:
    """Require an explicit model assessment; grounding alone is not entailment.

    The same review model reasons about support. Python enforces necessary
    source checks and never promotes a keyword/count heuristic into support.
    This is a model assessment, not an independent guarantee of correctness.
    """
    evidence = [*finding.evidence, *finding.related_evidence, *finding.conflicting_evidence]
    if not evidence:
        return Verdict.UNSUPPORTED, "No grounded quotation was attached to the finding."
    if finding.status == FindingStatus.MISSING:
        artifact = _artifact_name(" ".join([finding.title, *finding.missing_information]))
        if artifact:
            matches = {" ".join(match.groups()).lower() for item in evidence
                       for match in _ARTIFACT.finditer(item.exact_quote)}
            if artifact not in matches:
                return Verdict.UNSUPPORTED, f"Evidence does not identify the specific missing {artifact}."
            if document is not None:
                # A labelled attachment heading defeats an unqualified absence
                # finding. Absence of a heading alone does NOT prove absence.
                heading = re.compile(r"(?im)^\s*" + re.escape(artifact).replace(r"\ ", r"\s+") + r"\s*(?:[:–-]|$)")
                if any(heading.search(page.text) for page in document.pages):
                    return Verdict.PARTIALLY_SUPPORTED, "A possible attachment heading is present. Establish whether its contents were supplied."
    if finding.conflicting_evidence:
        # Require two separate, non-overlapping source spans. A single clause
        # can still be genuinely ambiguous without contradicting another clause.
        if not any(
            left.page_number != right.page_number or left.end_offset <= right.start_offset or right.end_offset <= left.start_offset
            for left in finding.evidence for right in finding.conflicting_evidence
        ):
            return Verdict.UNSUPPORTED, "Contradiction lacks separate grounded passages."
    if finding.status == FindingStatus.UNVERIFIED:
        return Verdict.UNSUPPORTED, "The reviewer explicitly reports the finding as unverified."
    if not finding.semantic_support_reason.strip() or finding.semantic_support_verdict is None:
        return Verdict.UNSUPPORTED, "Grounded quotations are present, but semantic support was not assessed."
    verdict = finding.semantic_support_verdict
    return verdict, "Model evidence assessment: " + finding.semantic_support_reason


def _coalesce_findings(findings: list[Finding]) -> list[Finding]:
    """Preserve the best grounded version of a duplicate; merge its references."""
    result: dict[str, Finding] = {}
    rank = {Verdict.SUPPORTED: 3, Verdict.AMBIGUOUS: 2, Verdict.PARTIALLY_SUPPORTED: 1, Verdict.UNSUPPORTED: 0}
    for item in findings:
        old = result.get(item.finding_id)
        if old is None:
            result[item.finding_id] = item
            continue
        best, other = (item, old) if rank.get(item.verification_status, 0) > rank.get(old.verification_status, 0) else (old, item)
        result[item.finding_id] = best.model_copy(update={
            "rule_ids": sorted(set(best.rule_ids + other.rule_ids)),
            "related_criterion_ids": sorted(set(best.related_criterion_ids + other.related_criterion_ids)),
            "missing_information": list(dict.fromkeys(best.missing_information + other.missing_information)),
        })
    return list(result.values())


def _verification_for(findings: list[Finding], document: Document | None = None) -> list[VerificationResult]:
    results: list[VerificationResult] = []
    for finding in findings:
        verdict, explanation = semantic_verdict(finding, document)
        results.append(
            VerificationResult(
                finding_id=finding.finding_id,
                verdict=verdict,
                explanation=explanation,
            )
        )
    return results


def apply_verification(findings: list[Finding], document: Document | None = None) -> list[Finding]:
    updated: list[Finding] = []
    for finding in findings:
        verdict, _explanation = semantic_verdict(finding, document)
        updated.append(finding.model_copy(update={"verification_status": verdict}))
    return updated


_CONTRACT_TYPE_ALIASES = {
    "SERVICE AGREEMENT": ContractType.SERVICE_AGREEMENT,
    "SERVICES AGREEMENT": ContractType.SERVICE_AGREEMENT,
    "TECHNOLOGY SERVICES AGREEMENT": ContractType.SERVICE_AGREEMENT,
    "MASTER SERVICE AGREEMENT": ContractType.MASTER_SERVICE_AGREEMENT,
    "MASTER SERVICES AGREEMENT": ContractType.MASTER_SERVICE_AGREEMENT,
    "MSA": ContractType.MASTER_SERVICE_AGREEMENT,
    "NDA": ContractType.NON_DISCLOSURE_AGREEMENT,
    "NON DISCLOSURE AGREEMENT": ContractType.NON_DISCLOSURE_AGREEMENT,
    "NON-DISCLOSURE AGREEMENT": ContractType.NON_DISCLOSURE_AGREEMENT,
    "SAAS": ContractType.SOFTWARE_AS_A_SERVICE_AGREEMENT,
    "SOFTWARE AS A SERVICE AGREEMENT": ContractType.SOFTWARE_AS_A_SERVICE_AGREEMENT,
}


def _contract_type(value: str) -> ContractType:
    raw = (value or "").strip()
    try:
        return ContractType(raw)
    except ValueError:
        pass
    normalized = re.sub(r"[^A-Z0-9]+", " ", raw.upper()).strip()
    if normalized in _CONTRACT_TYPE_ALIASES:
        return _CONTRACT_TYPE_ALIASES[normalized]
    underscored = normalized.replace(" ", "_")
    try:
        return ContractType(underscored)
    except ValueError:
        return ContractType.UNKNOWN


def materialize_review(
    draft: ReviewResponse,
    document: Document,
) -> dict[str, Any]:
    verified, grounded, evidence_errors = resolve_shared_evidence(document, draft.evidence)
    assessments: list[CriterionAssessment] = []
    errors = list(evidence_errors)
    seen: dict[str, CriterionAssessmentDraft] = {}
    for rule in draft.rulebook_assessments:
        if rule.rule_id not in ALL_GENERAL_RULE_IDS:
            errors.append(f"invalid rule_id {rule.rule_id}")
            continue
        for item in rule.criterion_assessments:
            if item.criterion_id in seen and seen[item.criterion_id].model_dump() != item.model_dump():
                errors.append(f"conflicting duplicate assessment for {item.criterion_id}")
                continue
            seen[item.criterion_id] = item
            assessment, item_errors = materialize_criterion(item, grounded, verified)
            errors.extend(item_errors)
            if assessment is not None:
                assessments.append(assessment)
    expected = set(expected_criterion_ids())
    received = {item.criterion_id for item in assessments}
    missing = sorted(expected - received)
    if missing:
        errors.append("missing criterion assessments: " + ", ".join(missing))
    if draft.open_ended_review_status.value != "ASSESSED":
        errors.append("open-ended review was not completed")

    findings: list[Finding] = []
    for item in [*draft.findings, *draft.open_ended_findings]:
        finding, item_errors = materialize_finding(item, document, grounded)
        errors.extend(item_errors)
        if finding is not None:
            findings.append(finding)
    findings = _coalesce_findings(apply_verification(findings, document))

    applicability: list[RuleAssignment] = []
    outcomes: list[RuleOutcome] = []
    by_rule: dict[str, list[CriterionAssessment]] = {}
    for assessment in assessments:
        by_rule.setdefault(assessment.rule_id, []).append(assessment)
    for rule_id in sorted(ALL_GENERAL_RULE_IDS):
        rows = by_rule.get(rule_id) or []
        applicable = any(row.applicability == Applicability.APPLICABLE for row in rows) or rule_id in MANDATORY_RULE_IDS
        reason = next((row.reasoning for row in rows if row.reasoning), "Criterion assessments recorded.")
        applicability.append(
            RuleAssignment(
                rule_id=rule_id,
                applicable=True if rule_id in MANDATORY_RULE_IDS else applicable,
                applicability_reason=reason,
            )
        )
        classification = FindingStatus.UNVERIFIED
        order = [
            FindingStatus.RISK_IDENTIFIED,
            FindingStatus.MISSING,
            FindingStatus.AMBIGUOUS,
            FindingStatus.UNVERIFIED,
            FindingStatus.CLEAR,
            FindingStatus.NOT_APPLICABLE,
        ]
        present = {row.proposed_outcome for row in rows}
        for candidate in order:
            if candidate in present:
                classification = candidate
                break
        outcomes.append(
            RuleOutcome(
                rule_id=rule_id,
                classification=classification,
                finding_ids=[f.finding_id for f in findings if rule_id in (f.rule_ids or [f.rule_id])],
            )
        )

    mapped_type = _contract_type(draft.contract_type)
    classification = ContractClassification(
        primary_type=mapped_type,
        confidence=Confidence.HIGH if mapped_type != ContractType.UNKNOWN else Confidence.LOW,
        explanation=(
            f"Contract type identified by the review agent as {draft.contract_type}."
            if mapped_type != ContractType.UNKNOWN
            else f"Contract type {draft.contract_type!r} could not be mapped to a canonical type."
        ),
        evidence=[],
    )
    return {
        "findings": findings,
        "classification": classification,
        "rule_applicability": applicability,
        "rule_outcomes": outcomes,
        "verification_results": _verification_for(findings, document),
        "criterion_assessments": assessments,
        "verified_evidence": {item.evidence_id: item for item in verified.values()},
        "extracted_facts": list(draft.extracted_facts),
        "open_ended_review_status": draft.open_ended_review_status.value,
        "investigation_requests": list(draft.unresolved_questions),
        "contracting_parties": list(draft.contracting_parties),
        "validation_errors": errors,
        "local_evidence": verified,
    }


def materialize_targeted(
    draft: TargetedReviewResponse,
    document: Document,
    existing_evidence: dict[str, VerifiedEvidence] | None = None,
) -> dict[str, Any]:
    verified, grounded, errors = resolve_shared_evidence(document, draft.evidence)
    known = {**_index_existing_evidence(existing_evidence), **verified}
    assessments: list[CriterionAssessment] = []
    for item in [*draft.corrected_criterion_assessments, *draft.missing_criterion_assessments]:
        assessment, item_errors = materialize_criterion(item, grounded, known)
        errors.extend(item_errors)
        if assessment is not None:
            assessments.append(assessment)
    findings: list[Finding] = []
    for item in [*draft.corrected_findings, *draft.new_related_findings]:
        finding, item_errors = materialize_finding(item, document, grounded, known)
        errors.extend(item_errors)
        if finding is not None:
            findings.append(finding)
    findings = _coalesce_findings(apply_verification(findings, document))
    return {
        "findings": findings,
        "criterion_assessments": assessments,
        "verified_evidence": {item.evidence_id: item for item in verified.values()},
        "verification_results": _verification_for(findings, document),
        "retractions": [item.finding_id for item in draft.finding_retractions],
        "validation_errors": errors,
        "remaining_unresolved_deficiencies": list(draft.remaining_unresolved_deficiencies),
        "open_ended_review_status": draft.open_ended_review_status.value if draft.open_ended_review_status else None,
    }


def materialize_investigation(
    draft: InvestigationResponse,
    document: Document,
    existing_evidence: dict[str, VerifiedEvidence] | None = None,
) -> dict[str, Any]:
    verified, grounded, errors = resolve_shared_evidence(document, draft.evidence)
    known = {**_index_existing_evidence(existing_evidence), **verified}
    assessments: list[CriterionAssessment] = []
    for item in draft.updated_assessments:
        assessment, item_errors = materialize_criterion(item, grounded, known)
        errors.extend(item_errors)
        if assessment is not None:
            assessments.append(assessment)
    findings: list[Finding] = []
    for item in draft.affected_findings:
        finding, item_errors = materialize_finding(item, document, grounded, known)
        errors.extend(item_errors)
        if finding is not None:
            findings.append(finding)
    findings = _coalesce_findings(apply_verification(findings, document))
    return {
        "findings": findings,
        "criterion_assessments": assessments,
        "verified_evidence": {item.evidence_id: item for item in verified.values()},
        "verification_results": _verification_for(findings, document),
        "validation_errors": errors,
        "remaining_uncertainty": draft.remaining_uncertainty,
        "missing_external_information": draft.missing_external_information,
        "investigation_question_id": draft.investigation_question_id,
    }


def ground_quote(document: Document, draft: Any) -> list[Evidence]:
    """Resolve one quotation draft against extracted page text."""
    quote = str(getattr(draft, "exact_quote", "") or "")
    page_number = getattr(draft, "page_number", None)
    matches = find_quote_matches(document, quote, page_number=page_number)
    if len(matches) != 1:
        return []
    match = matches[0]
    return [
        Evidence(
            document_id=document.document_id,
            section_id=str(getattr(draft, "section_id", "") or getattr(draft, "section_label", "") or ""),
            page_number=match.page_number,
            exact_quote=match.page_slice,
            start_offset=match.start_offset,
            end_offset=match.end_offset,
            citation_match=CitationMatchStatus.EXACT,
        )
    ]


def _index_existing_evidence(
    existing_evidence: dict[str, VerifiedEvidence] | None,
) -> dict[str, VerifiedEvidence]:
    indexed: dict[str, VerifiedEvidence] = {}
    for key, item in (existing_evidence or {}).items():
        indexed[key] = item
        indexed[item.evidence_id] = item
    return indexed


def coverage_gaps(*, applicability: list[RuleAssignment], outcomes: list[RuleOutcome]) -> list[str]:
    assigned = {item.rule_id for item in applicability}
    decided = {item.rule_id for item in outcomes}
    return sorted((ALL_GENERAL_RULE_IDS - assigned) | (ALL_GENERAL_RULE_IDS - decided))
