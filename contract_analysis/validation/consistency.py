"""Deterministic consistency checks after a review has been merged into state."""

from __future__ import annotations

import json
import re
from typing import Any

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    CalculationRecord,
    Finding,
    FindingStatus,
    IssueType,
    ToolResult,
    ValidationIssue,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.tools.calculator import Calculator, CalculatorError
from contract_analysis.validation.interpretation import (
    competing_interpretation_count,
    derive_interpretation_status,
    needs_human_interpretation,
)

_CALCULATOR = Calculator()
_ADVERSE = {
    FindingStatus.RISK_IDENTIFIED,
    FindingStatus.MISSING,
    FindingStatus.AMBIGUOUS,
    FindingStatus.UNVERIFIED,
}
_MATERIAL_SEVERITIES = {"MEDIUM", "HIGH", "CRITICAL"}
_NUMERIC_DISCREPANCY = re.compile(
    r"\b(?:discrepanc\w*|mismatch|shortfall|does not (?:equal|match)|difference of)\b",
    re.IGNORECASE,
)


def _issue(
    *,
    key_parts: tuple[str, ...],
    finding_id: str | None,
    rule_id: str | None,
    issue_type: IssueType,
    explanation: str,
    suggested_followup: str,
    requires_human_review: bool = False,
) -> ValidationIssue:
    return ValidationIssue(
        issue_id=stable_id("issue", *key_parts),
        finding_id=finding_id,
        rule_id=rule_id,
        issue_type=issue_type,
        explanation=explanation,
        suggested_followup=suggested_followup,
        requires_human_review=requires_human_review,
    )


def _findings(state: ReviewState) -> list[Finding]:
    return [record.current for record in (state.get("findings") or {}).values()]


def _finding_map(state: ReviewState) -> dict[str, Finding]:
    return {record.current.finding_id: record.current for record in (state.get("findings") or {}).values()}


def validate_review_consistency(state: ReviewState) -> list[ValidationIssue]:
    """Return deterministic consistency issues for the current review state."""
    issues: list[ValidationIssue] = []
    issues.extend(_rule_finding_issues(state))
    issues.extend(_ambiguity_classification_issues(state))
    issues.extend(_human_escalation_issues(state))
    issues.extend(_verification_completeness_issues(state))
    issues.extend(_calculation_association_issues(state))
    return issues


def _rule_finding_issues(state: ReviewState) -> list[ValidationIssue]:
    findings = _finding_map(state)
    issues: list[ValidationIssue] = []
    seen: set[tuple[str, str]] = set()
    for rule_id, outcome in (state.get("rule_outcomes") or {}).items():
        if outcome.classification != FindingStatus.CLEAR:
            continue
        linked = [findings[fid] for fid in outcome.finding_ids if fid in findings]
        for finding in linked:
            if finding.status not in _ADVERSE:
                continue
            key = (finding.finding_id, rule_id)
            if key in seen:
                continue
            seen.add(key)
            issues.append(
                _issue(
                    key_parts=("rule_outcome", rule_id, finding.finding_id),
                    finding_id=finding.finding_id,
                    rule_id=rule_id,
                    issue_type=IssueType.INCONSISTENT_RULE_OUTCOME,
                    explanation=(
                        f"Rule {rule_id} is CLEAR but references adverse finding "
                        f"{finding.finding_id} classified {finding.status.value}."
                    ),
                    suggested_followup=(
                        "Align the rule outcome with the linked finding, or unlink the "
                        "adverse finding from this CLEAR rule."
                    ),
                )
            )
    for finding in findings.values():
        rule_ids = list(dict.fromkeys([finding.rule_id, *finding.rule_ids]))
        if finding.status not in _ADVERSE:
            continue
        for rule_id in rule_ids:
            outcome = (state.get("rule_outcomes") or {}).get(rule_id)
            if outcome is None or outcome.classification != FindingStatus.CLEAR:
                continue
            key = (finding.finding_id, rule_id)
            if key in seen:
                continue
            seen.add(key)
            issues.append(
                _issue(
                    key_parts=("finding_rule", finding.finding_id, rule_id),
                    finding_id=finding.finding_id,
                    rule_id=rule_id,
                    issue_type=IssueType.INCONSISTENT_RULE_OUTCOME,
                    explanation=(
                        f"Finding {finding.finding_id} is {finding.status.value} but "
                        f"rule {rule_id} is classified CLEAR."
                    ),
                    suggested_followup=(
                        "Update the rule outcome classification to match the adverse finding."
                    ),
                )
            )
    return issues


def _ambiguity_classification_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for finding in _findings(state):
        interpretation = derive_interpretation_status(finding)
        if competing_interpretation_count(finding) < 2:
            continue
        if interpretation.value != "UNRESOLVED":
            continue
        if finding.status == FindingStatus.AMBIGUOUS:
            continue
        issues.append(
            _issue(
                key_parts=("ambiguity_class", finding.finding_id),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id,
                issue_type=IssueType.INCONSISTENT_FINDING_CLASSIFICATION,
                explanation=(
                    f"Finding {finding.finding_id} has {competing_interpretation_count(finding)} "
                    f"competing interpretations and interpretation status {interpretation.value}, "
                    f"but classification is {finding.status.value}."
                ),
                suggested_followup=(
                    "Reassess the classification against the ambiguity criteria. "
                    "If both material interpretations remain supported, classify the "
                    "finding as AMBIGUOUS and provide a human clarification question."
                ),
            )
        )
    return issues


def _human_escalation_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for finding in _findings(state):
        if not needs_human_interpretation(finding):
            continue
        if finding.status != FindingStatus.AMBIGUOUS:
            continue
        if _is_minor_ambiguity(finding):
            continue
        missing_details = competing_interpretation_count(finding) < 2 or not any(
            item.strip() for item in finding.missing_information
        )
        if missing_details:
            issues.append(
                _issue(
                    key_parts=("ambiguity_details", finding.finding_id),
                    finding_id=finding.finding_id,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Material unresolved ambiguity {finding.finding_id} is missing "
                        "competing interpretations or a clarification question."
                    ),
                    suggested_followup=(
                        "Provide at least two alternative interpretations and a human "
                        "clarification question for this finding."
                    ),
                )
            )
            continue
        issues.append(
            _issue(
                key_parts=("ambiguity_human", finding.finding_id),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id,
                issue_type=IssueType.AMBIGUITY,
                explanation=(
                    f"Finding {finding.finding_id} has unresolved competing interpretations."
                ),
                suggested_followup="Request human judgment for the unresolved interpretation.",
                requires_human_review=True,
            )
        )
    return issues


def _verification_completeness_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    findings = _finding_map(state)
    results = state.get("verification_results") or {}
    for finding in findings.values():
        if finding.status not in _ADVERSE:
            continue
        result = results.get(finding.finding_id)
        if result is None:
            issues.append(
                _issue(
                    key_parts=("verification_missing", finding.finding_id),
                    finding_id=finding.finding_id,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Adverse finding {finding.finding_id} has no current semantic "
                        "verification result."
                    ),
                    suggested_followup="Return exactly one verification result for this finding.",
                )
            )
            continue
        if (
            finding.verification_status is not None
            and finding.verification_status != result.verdict
        ):
            issues.append(
                _issue(
                    key_parts=("verification_mismatch", finding.finding_id),
                    finding_id=finding.finding_id,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Finding {finding.finding_id} verification_status "
                        f"{finding.verification_status.value} does not match "
                        f"VerificationResult.verdict {result.verdict.value}."
                    ),
                    suggested_followup="Make the finding verdict and verification result agree.",
                )
            )
    return issues


def _calculation_association_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    tool_results = list((state.get("tool_results") or {}).values())
    for finding in _findings(state):
        seen_ids: set[str] = set()
        for index, record in enumerate(finding.calculation_records):
            calc_id = record.calculation_id or f"{finding.finding_id}:{index}"
            if calc_id in seen_ids:
                issues.append(
                    _issue(
                        key_parts=("calculation_dup", finding.finding_id, calc_id),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=(
                            f"Finding {finding.finding_id} repeats calculation_id {calc_id}."
                        ),
                        suggested_followup="Give each calculation record a unique calculation_id.",
                    )
                )
            seen_ids.add(calc_id)
            if not record.operation or not record.input_values or record.result == "":
                issues.append(
                    _issue(
                        key_parts=("calculation_incomplete", finding.finding_id, calc_id),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=(
                            f"Calculation {calc_id} on finding {finding.finding_id} is missing "
                            "an operation, operands, or result."
                        ),
                        suggested_followup="Record the calculator operation, operands, and result.",
                    )
                )
                continue
            calculator_used = any(
                item.name == "calculate" and item.ok for item in tool_results
            )
            tool_match = _matching_calculator_result(tool_results, record)
            if calculator_used and tool_match is None:
                issues.append(
                    _issue(
                        key_parts=("calculation_unrecorded", finding.finding_id, calc_id),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=(
                            f"Calculation {calc_id} on finding {finding.finding_id} does not "
                            "match a recorded calculator tool execution."
                        ),
                        suggested_followup=(
                            "Record the calculator operation, operands, and result from the "
                            "executed tool call."
                        ),
                    )
                )
            elif tool_match is not None and not _results_match(record.result, tool_match):
                issues.append(
                    _issue(
                        key_parts=("calculation_tool", finding.finding_id, calc_id),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=(
                            f"Calculation {calc_id} result {record.result!r} does not match "
                            f"the recorded calculator tool result {tool_match!r}."
                        ),
                        suggested_followup="Use the recorded calculator tool result.",
                    )
                )
        if _claims_numeric_discrepancy(finding) and not finding.calculation_records:
            issues.append(
                _issue(
                    key_parts=("calculation_missing", finding.finding_id),
                    finding_id=finding.finding_id,
                    rule_id=finding.rule_id,
                    issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                    explanation=(
                        f"Financial finding {finding.finding_id} claims a numeric discrepancy "
                        "without a supporting calculation record."
                    ),
                    suggested_followup=(
                        "Attach the calculator operation, operands, and result that support "
                        "the numeric discrepancy."
                    ),
                )
            )
    return issues


def _is_minor_ambiguity(finding: Finding) -> bool:
    if finding.severity.value not in {"NONE", "LOW"}:
        return False
    if finding.conflicting_evidence:
        return False
    if competing_interpretation_count(finding) >= 2 and finding.consequences.strip():
        return False
    return True


def _claims_numeric_discrepancy(finding: Finding) -> bool:
    rule_ids = [finding.rule_id, *finding.rule_ids]
    if not any(str(rule_id).startswith("FIN-") for rule_id in rule_ids):
        return False
    text = " ".join(
        [
            finding.title,
            finding.observation,
            finding.reasoning,
            finding.consequences,
        ]
    )
    return bool(_NUMERIC_DISCREPANCY.search(text))


def _matching_calculator_result(tool_results: list[ToolResult], record: CalculationRecord) -> str | None:
    for item in tool_results:
        if item.name != "calculate" or not item.ok:
            continue
        payload = _parse_tool_payload(item.content)
        if payload is None:
            continue
        operation = str(payload.get("operation") or "")
        operands = (
            payload.get("inputs")
            or payload.get("operands")
            or payload.get("input_values")
            or {}
        )
        if operation != record.operation:
            continue
        if not isinstance(operands, dict):
            continue
        recorded = {str(k): str(v) for k, v in record.input_values.items()}
        executed = {
            str(k): str(v)
            for k, v in operands.items()
            if v is not None and str(v) != ""
        }
        if any(executed.get(key) != value for key, value in recorded.items()):
            continue
        result = payload.get("result")
        if result is None:
            continue
        return str(result)
    return None


def _parse_tool_payload(content: str) -> dict[str, Any] | None:
    text = (content or "").strip()
    if not text:
        return None
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


def _results_match(recorded: str, computed: str) -> bool:
    try:
        from decimal import Decimal, InvalidOperation

        return Decimal(str(recorded).strip()) == Decimal(str(computed).strip())
    except (InvalidOperation, ValueError):
        return str(recorded).strip() == str(computed).strip()


def calculation_replay_issues(findings: list[Finding]) -> list[ValidationIssue]:
    """Replay recorded calculations. Kept for the existing validate_review helper."""
    issues: list[ValidationIssue] = []
    for finding in findings:
        for index, record in enumerate(finding.calculation_records):
            calc_id = record.calculation_id or str(index)
            try:
                computed = _CALCULATOR.compute(record.operation, dict(record.input_values))
            except (CalculatorError, KeyError, TypeError, ValueError) as exc:
                issues.append(
                    _issue(
                        key_parts=("calculation", finding.finding_id, calc_id),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=f"Calculation {record.operation!r} could not be reproduced: {exc}.",
                        suggested_followup="Recompute using the deterministic calculator and original inputs.",
                    )
                )
                continue
            if not _results_match(record.result, computed.result):
                issues.append(
                    _issue(
                        key_parts=("calculation_mismatch", finding.finding_id, calc_id),
                        finding_id=finding.finding_id,
                        rule_id=finding.rule_id,
                        issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                        explanation=(
                            f"Recorded calculation result {record.result!r} does not match "
                            f"the deterministic result {computed.result!r}."
                        ),
                        suggested_followup="Replace the recorded result with the calculator output.",
                    )
                )
    return issues
