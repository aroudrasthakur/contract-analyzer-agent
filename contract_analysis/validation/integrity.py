"""Deterministic integrity checks over structured review state.

Python enforces identities, references, citation-independent bookkeeping,
recorded arithmetic, and human-review associations. Contractual meaning,
classification, and whether a calculation is commercially required stay
with the review agent.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from contract_analysis.core.ids import stable_id
from contract_analysis.core.models import (
    CalculationRecord,
    Finding,
    FindingRecord,
    FindingStatus,
    IssueType,
    Severity,
    ToolResult,
    ValidationIssue,
    Verdict,
    current_semantic_verification,
)
from contract_analysis.core.state import ReviewState
from contract_analysis.human_review.package import package_from_review_item
from contract_analysis.rules.registry import ALL_GENERAL_RULE_IDS, MANDATORY_RULE_IDS
from contract_analysis.tools.calculator import (
    REGISTERED_CALCULATOR_OPERATIONS,
    Calculator,
    CalculatorError,
)

_CALCULATOR = Calculator()

_REQUIRED_OPERANDS: dict[str, tuple[str, ...]] = {
    "add": ("a", "b"),
    "subtract": ("a", "b"),
    "multiply": ("a", "b"),
    "divide": ("a", "b"),
    "percentage": ("amount", "rate"),
    "percentage_change": ("old_value", "new_value"),
    "recurring_total": ("amount", "periods"),
    "simple_interest": ("principal", "annual_rate", "years"),
    "compound_interest": (
        "principal",
        "annual_rate",
        "years",
        "compounding_frequency",
    ),
    "add_calendar_days": ("date", "days"),
    "subtract_calendar_days": ("date", "days"),
    "date_difference": ("start_date", "end_date"),
    "add_months": ("date", "months"),
    "subtract_months": ("date", "months"),
    "add_years": ("date", "years"),
    "subtract_years": ("date", "years"),
    "add_business_days": ("date", "days", "business_calendar"),
    "subtract_business_days": ("date", "days", "business_calendar"),
}


def calculation_results_match(recorded: str, computed: str) -> bool:
    """Treat numerically equal amounts as a match, including 12000 and 12000.00."""
    from decimal import Decimal, InvalidOperation

    recorded_text = str(recorded).strip()
    computed_text = str(computed).strip()
    try:
        return Decimal(recorded_text) == Decimal(computed_text)
    except (InvalidOperation, ValueError):
        return recorded_text == computed_text


def synchronize_verification_mirrors(
    findings: Mapping[str, FindingRecord],
    verification_results: Mapping[str, Any] | None,
) -> dict[str, FindingRecord]:
    """Copy the canonical verdict onto Finding.verification_status."""
    synced: dict[str, FindingRecord] = {}
    results = verification_results or {}
    for finding_id, record in findings.items():
        verdict = current_semantic_verification(record.current, results)
        if verdict != record.current.verification_status:
            synced[finding_id] = record.model_copy(
                update={
                    "current": record.current.model_copy(
                        update={"verification_status": verdict}
                    )
                }
            )
        else:
            synced[finding_id] = record
    return synced


def validate_review_integrity(state: ReviewState) -> list[ValidationIssue]:
    """Return structural integrity issues for the current review state."""
    issues: list[ValidationIssue] = []
    issues.extend(_identity_issues(state))
    issues.extend(_rule_row_issues(state))
    issues.extend(_reference_issues(state))
    issues.extend(_rule_association_issues(state))
    issues.extend(calculation_issues(_current_findings(state), state))
    issues.extend(verification_issues(state))
    issues.extend(_human_association_issues(state))
    issues.sort(key=lambda item: item.issue_id)
    return issues


def repair_deterministic_calculations(
    findings: Mapping[str, FindingRecord],
) -> dict[str, FindingRecord]:
    """Replace recorded results that Python can recompute from stored operands."""
    repaired: dict[str, FindingRecord] = {}
    for finding_id, record in findings.items():
        current = record.current
        changed = False
        updated_records: list[CalculationRecord] = []
        for item in current.calculation_records:
            operation = (item.operation or "").strip().lower()
            if (
                not operation
                or operation not in REGISTERED_CALCULATOR_OPERATIONS
                or not item.input_values
            ):
                updated_records.append(item)
                continue
            missing = [
                name
                for name in _REQUIRED_OPERANDS.get(operation, ())
                if not str(item.input_values.get(name, "")).strip()
            ]
            if missing:
                updated_records.append(item)
                continue
            try:
                computed = _CALCULATOR.compute(operation, dict(item.input_values))
            except (CalculatorError, KeyError, TypeError, ValueError):
                updated_records.append(item)
                continue
            updates: dict[str, Any] = {}
            if str(item.result).strip() and not calculation_results_match(
                item.result, computed.result
            ):
                updates["result"] = computed.result
            if not (item.unit or "").strip() and (computed.unit or "").strip():
                updates["unit"] = computed.unit
            if not (item.currency or "").strip() and (computed.currency or "").strip():
                updates["currency"] = computed.currency
            if updates:
                updated_records.append(item.model_copy(update=updates))
                changed = True
            else:
                updated_records.append(item)
        if changed:
            repaired[finding_id] = record.model_copy(
                update={
                    "current": current.model_copy(
                        update={"calculation_records": updated_records}
                    )
                }
            )
        else:
            repaired[finding_id] = record
    return repaired


def calculation_issues(
    findings: list[Finding],
    state: ReviewState | None = None,
) -> list[ValidationIssue]:
    """Validate calculation records stored on the finding that owns them."""
    issues: list[ValidationIssue] = []
    tool_results = list(((state or {}).get("tool_results") or {}).values())
    for finding in findings:
        for index, record in enumerate(finding.calculation_records):
            issues.extend(
                _one_calculation_issues(finding, record, index, tool_results)
            )
    return issues


def verification_issues(state: ReviewState) -> list[ValidationIssue]:
    """Check canonical verification identity and semantic support.

    Finding classification is independent of the verification verdict. An
    AMBIGUOUS finding with a SUPPORTED verdict is valid and is not rewritten
    here. Missing or unsupported verification is a semantic reassessment.
    """
    issues: list[ValidationIssue] = []
    findings = state.get("findings") or {}
    results = state.get("verification_results") or {}
    seen_result_ids: set[str] = set()

    for key, result in results.items():
        finding_id = str(getattr(result, "finding_id", "") or "")
        if finding_id in seen_result_ids:
            issues.append(
                _issue(
                    key_parts=("verification_duplicate", finding_id or str(key)),
                    finding_id=finding_id or None,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Duplicate current verification records for finding "
                        f"{finding_id or key}."
                    ),
                    suggested_followup=(
                        "Keep exactly one current VerificationResult for this finding_id."
                    ),
                )
            )
        if finding_id:
            seen_result_ids.add(finding_id)
        if finding_id and str(key) != finding_id:
            issues.append(
                _issue(
                    key_parts=("verification_key", str(key), finding_id),
                    finding_id=finding_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Verification record key {key!r} does not match "
                        f"finding_id {finding_id}."
                    ),
                    suggested_followup=(
                        "Store the verification result under its finding_id."
                    ),
                )
            )
        if finding_id not in findings:
            issues.append(
                _issue(
                    key_parts=("verification_orphan", finding_id or str(key)),
                    finding_id=finding_id or None,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Verification result references unknown finding "
                        f"{finding_id or key}."
                    ),
                    suggested_followup="Associate verification with an existing finding_id.",
                )
            )
            continue
        finding = findings[finding_id].current
        verdict = current_semantic_verification(finding, results)
        if verdict in {Verdict.UNSUPPORTED, Verdict.PARTIALLY_SUPPORTED}:
            issues.append(
                _issue(
                    key_parts=("verification", finding_id, verdict.value),
                    finding_id=finding_id,
                    rule_id=finding.rule_id or None,
                    issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                    explanation=(
                        result.explanation
                        or f"Finding {finding_id} is {verdict.value}."
                    ),
                    suggested_followup=(
                        f"SEMANTIC_REASSESSMENT: Reassess finding {finding_id} against "
                        "the cited source text. Do not change classification unless "
                        "the evidence requires it."
                    ),
                    requires_human_review=(
                        verdict == Verdict.UNSUPPORTED
                        and finding.severity in {Severity.HIGH, Severity.CRITICAL}
                    ),
                )
            )

    for finding_id, record in findings.items():
        finding = record.current
        if finding_id in results:
            continue
        if finding.verification_status is not None:
            continue
        issues.append(
            _issue(
                key_parts=("verification_missing", finding_id),
                finding_id=finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.INCOMPLETE_ANALYSIS,
                explanation=(
                    f"Finding {finding_id} has no current semantic verification result."
                ),
                suggested_followup=(
                    f"Return exactly one verification result for finding {finding_id}."
                ),
            )
        )
    return issues


def _current_findings(state: ReviewState) -> list[Finding]:
    return [record.current for record in (state.get("findings") or {}).values()]


def _known_rule_ids(state: ReviewState) -> set[str]:
    loaded = {rule.rule_id for rule in (state.get("review_rules") or [])}
    return loaded or set(ALL_GENERAL_RULE_IDS)


def _issue(
    *,
    key_parts: tuple[str, ...],
    issue_type: IssueType,
    explanation: str,
    suggested_followup: str,
    finding_id: str | None = None,
    rule_id: str | None = None,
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


def _identity_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    seen: set[str] = set()
    for key, record in (state.get("findings") or {}).items():
        finding_id = record.current.finding_id
        if not finding_id or not record.current.title or not record.current.observation:
            issues.append(
                _issue(
                    key_parts=("finding_structure", finding_id or str(key) or "missing"),
                    finding_id=finding_id or None,
                    rule_id=record.current.rule_id or None,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        "Finding is missing a stable identifier, title, or observation."
                    ),
                    suggested_followup="Return a complete finding structure.",
                )
            )
        if str(key) != record.finding_id or record.finding_id != finding_id:
            issues.append(
                _issue(
                    key_parts=("finding_key", str(key), record.finding_id, finding_id),
                    finding_id=finding_id or None,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Finding record key {key!r} does not match finding_id "
                        f"{finding_id!r}."
                    ),
                    suggested_followup="Store each finding under its finding_id.",
                )
            )
        if finding_id in seen:
            issues.append(
                _issue(
                    key_parts=("finding_duplicate", finding_id),
                    finding_id=finding_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=f"Duplicate finding identifier {finding_id}.",
                    suggested_followup="Keep finding_id values unique.",
                )
            )
        if finding_id:
            seen.add(finding_id)
    return issues


def _rule_row_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    known = _known_rule_ids(state)
    assignments = state.get("rule_applicability") or {}
    outcomes = state.get("rule_outcomes") or {}
    loaded = [rule.rule_id for rule in (state.get("review_rules") or [])]
    required = loaded or sorted(known)

    for rule_id in required:
        if rule_id not in known:
            issues.append(
                _issue(
                    key_parts=("unknown_loaded_rule", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=f"Loaded rule identifier {rule_id} is not valid.",
                    suggested_followup="Use only identifiers from the loaded general rulebook.",
                )
            )
        if rule_id not in outcomes:
            issues.append(
                _issue(
                    key_parts=("missing_outcome_row", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.MISSING_RULE_EVALUATION,
                    explanation=f"Rule {rule_id} has no outcome row.",
                    suggested_followup=f"Record a rule outcome for {rule_id}.",
                )
            )

    for rule_id, assignment in assignments.items():
        if rule_id not in known:
            issues.append(
                _issue(
                    key_parts=("unknown_assignment", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=f"Applicability row cites unknown rule {rule_id}.",
                    suggested_followup="Use only identifiers from the loaded general rulebook.",
                )
            )
        if rule_id in MANDATORY_RULE_IDS and not assignment.applicable:
            issues.append(
                _issue(
                    key_parts=("mandatory_exclusion_row", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=f"Mandatory rule {rule_id} must not be marked not applicable.",
                    suggested_followup=f"Evaluate mandatory rule {rule_id}.",
                )
            )

    for rule_id, outcome in outcomes.items():
        if rule_id not in known:
            issues.append(
                _issue(
                    key_parts=("unknown_outcome", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=f"Rule outcome cites unknown rule {rule_id}.",
                    suggested_followup="Use only identifiers from the loaded general rulebook.",
                )
            )
        if rule_id in MANDATORY_RULE_IDS and outcome.classification == FindingStatus.NOT_APPLICABLE:
            issues.append(
                _issue(
                    key_parts=("mandatory_outcome", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=f"Mandatory rule {rule_id} cannot have outcome NOT_APPLICABLE.",
                    suggested_followup=f"Evaluate mandatory rule {rule_id}.",
                )
            )
    return issues


def _reference_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    known_rules = _known_rule_ids(state)
    known_findings = set((state.get("findings") or {}).keys())
    for finding in _current_findings(state):
        cited = [finding.rule_id, *finding.rule_ids]
        unknown = [rule_id for rule_id in cited if rule_id and rule_id not in known_rules]
        if unknown:
            issues.append(
                _issue(
                    key_parts=("unknown_rule", finding.finding_id, ",".join(unknown)),
                    finding_id=finding.finding_id,
                    rule_id=unknown[0],
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Finding {finding.finding_id} cites unknown rule identifiers: {unknown}."
                    ),
                    suggested_followup="Use only identifiers from the loaded general rulebook.",
                )
            )
        for assessment in finding.criterion_assessments:
            if assessment.rule_id and assessment.rule_id not in known_rules:
                issues.append(
                    _issue(
                        key_parts=(
                            "unknown_criterion_rule",
                            finding.finding_id,
                            assessment.rule_id,
                        ),
                        finding_id=finding.finding_id,
                        rule_id=assessment.rule_id,
                        issue_type=IssueType.INCOMPLETE_ANALYSIS,
                        explanation=(
                            f"Finding {finding.finding_id} criterion cites unknown rule "
                            f"{assessment.rule_id}."
                        ),
                        suggested_followup="Use only identifiers from the loaded general rulebook.",
                    )
                )
    for outcome in (state.get("rule_outcomes") or {}).values():
        for finding_id in outcome.finding_ids:
            if finding_id not in known_findings:
                issues.append(
                    _issue(
                        key_parts=("outcome_unknown_finding", outcome.rule_id, finding_id),
                        finding_id=finding_id,
                        rule_id=outcome.rule_id,
                        issue_type=IssueType.INCOMPLETE_ANALYSIS,
                        explanation=(
                            f"Rule outcome {outcome.rule_id} references unknown finding "
                            f"{finding_id}."
                        ),
                        suggested_followup=(
                            f"Remove {finding_id} from rule {outcome.rule_id} or restore "
                            "the missing finding."
                        ),
                    )
                )
    return issues


def _rule_association_issues(state: ReviewState) -> list[ValidationIssue]:
    """Flag structurally contradictory rule and finding associations.

    Classification alignment between a rule outcome and a finding is a
    semantic judgment and is not enforced here.
    """
    issues: list[ValidationIssue] = []
    assignments = state.get("rule_applicability") or {}
    outcomes = state.get("rule_outcomes") or {}
    findings = {
        record.current.finding_id: record.current
        for record in (state.get("findings") or {}).values()
    }

    for rule_id, outcome in outcomes.items():
        assignment = assignments.get(rule_id)
        if outcome.classification == FindingStatus.NOT_APPLICABLE and outcome.finding_ids:
            issues.append(
                _issue(
                    key_parts=("na_outcome_findings", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.CONTRADICTION,
                    explanation=(
                        f"Rule {rule_id} is NOT_APPLICABLE but still lists findings "
                        f"{list(outcome.finding_ids)}."
                    ),
                    suggested_followup=(
                        f"Clear finding_ids on excluded rule {rule_id}, or mark the "
                        "rule applicable and review it."
                    ),
                )
            )
        if assignment is not None and assignment.applicable and (
            outcome.classification == FindingStatus.NOT_APPLICABLE
        ):
            issues.append(
                _issue(
                    key_parts=("applicable_na_outcome", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=(
                        f"Applicable rule {rule_id} cannot have classification NOT_APPLICABLE."
                    ),
                    suggested_followup=f"Record a substantive outcome for {rule_id}.",
                )
            )
        if assignment is not None and (not assignment.applicable) and (
            outcome.classification != FindingStatus.NOT_APPLICABLE
        ):
            issues.append(
                _issue(
                    key_parts=("excluded_outcome", rule_id),
                    rule_id=rule_id,
                    issue_type=IssueType.INVALID_APPLICABILITY,
                    explanation=(
                        f"Excluded rule {rule_id} must have classification NOT_APPLICABLE."
                    ),
                    suggested_followup=f"Mark excluded rule {rule_id} as NOT_APPLICABLE.",
                )
            )
        for finding_id in outcome.finding_ids:
            finding = findings.get(finding_id)
            if finding is None:
                continue
            cited = {finding.rule_id, *finding.rule_ids}
            cited.discard("")
            if cited and rule_id not in cited:
                issues.append(
                    _issue(
                        key_parts=("outcome_unlinked_finding", rule_id, finding_id),
                        finding_id=finding_id,
                        rule_id=rule_id,
                        issue_type=IssueType.CONTRADICTION,
                        explanation=(
                            f"Rule {rule_id} lists finding {finding_id}, but that finding "
                            "does not cite the rule."
                        ),
                        suggested_followup=(
                            f"Associate finding {finding_id} with rule {rule_id}, or "
                            "remove the finding_id from the outcome."
                        ),
                    )
                )

    for finding in findings.values():
        cited = [rule_id for rule_id in [finding.rule_id, *finding.rule_ids] if rule_id]
        for rule_id in cited:
            assignment = assignments.get(rule_id)
            outcome = outcomes.get(rule_id)
            excluded = (assignment is not None and not assignment.applicable) or (
                outcome is not None
                and outcome.classification == FindingStatus.NOT_APPLICABLE
            )
            if excluded:
                issues.append(
                    _issue(
                        key_parts=("finding_excluded_rule", finding.finding_id, rule_id),
                        finding_id=finding.finding_id,
                        rule_id=rule_id,
                        issue_type=IssueType.CONTRADICTION,
                        explanation=(
                            f"Finding {finding.finding_id} cites excluded rule {rule_id}."
                        ),
                        suggested_followup=(
                            f"Mark {rule_id} applicable and review it, or unlink the finding."
                        ),
                    )
                )
    return issues


def _human_association_issues(state: ReviewState) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    analysis_id = str(state.get("analysis_id") or "").strip()
    known_findings = set((state.get("findings") or {}).keys())
    known_rules = _known_rule_ids(state)
    items = state.get("human_review_items") or {}
    decisions = state.get("human_decisions") or {}

    for review_id, item in items.items():
        if str(review_id) != item.review_id:
            issues.append(
                _issue(
                    key_parts=("review_key", str(review_id), item.review_id),
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Human review item key {review_id!r} does not match "
                        f"review_id {item.review_id}."
                    ),
                    suggested_followup="Store each review item under its review_id.",
                )
            )
        package = package_from_review_item(item)
        item_analysis = package.analysis_id.strip()
        if analysis_id and item_analysis and item_analysis != analysis_id:
            issues.append(
                _issue(
                    key_parts=("review_analysis", item.review_id),
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Review item {item.review_id} belongs to analysis "
                        f"{item_analysis}, not {analysis_id}."
                    ),
                    suggested_followup="Keep review items inside the analysis that created them.",
                    requires_human_review=True,
                )
            )
        unknown_findings = [
            finding_id
            for finding_id in item.related_finding_ids
            if finding_id not in known_findings
        ]
        if unknown_findings:
            issues.append(
                _issue(
                    key_parts=("review_unknown_finding", item.review_id),
                    finding_id=unknown_findings[0],
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Review item {item.review_id} references unknown findings "
                        f"{unknown_findings}."
                    ),
                    suggested_followup="Associate the review item with existing finding_id values.",
                    requires_human_review=True,
                )
            )
        unknown_rules = [
            rule_id for rule_id in item.related_rule_ids if rule_id and rule_id not in known_rules
        ]
        if unknown_rules:
            issues.append(
                _issue(
                    key_parts=("review_unknown_rule", item.review_id),
                    rule_id=unknown_rules[0],
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Review item {item.review_id} references unknown rules {unknown_rules}."
                    ),
                    suggested_followup="Use only identifiers from the loaded general rulebook.",
                )
            )

    for review_id, decision in decisions.items():
        if str(review_id) != decision.review_id:
            issues.append(
                _issue(
                    key_parts=("decision_key", str(review_id), decision.review_id),
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Human decision key {review_id!r} does not match "
                        f"review_id {decision.review_id}."
                    ),
                    suggested_followup="Store each human decision under its review_id.",
                    requires_human_review=True,
                )
            )
        if decision.review_id not in items:
            issues.append(
                _issue(
                    key_parts=("decision_unknown_review", decision.review_id),
                    issue_type=IssueType.INCOMPLETE_ANALYSIS,
                    explanation=(
                        f"Human decision references unknown review item {decision.review_id}."
                    ),
                    suggested_followup="Record decisions only for existing review_id values.",
                    requires_human_review=True,
                )
            )
    return issues


def _one_calculation_issues(
    finding: Finding,
    record: CalculationRecord,
    index: int,
    tool_results: list[ToolResult],
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    calc_label = f"{finding.finding_id}:{index}"
    operation = (record.operation or "").strip().lower()
    if not operation or not record.input_values or str(record.result).strip() == "":
        issues.append(
            _issue(
                key_parts=("calculation_incomplete", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Calculation {calc_label} on finding {finding.finding_id} is missing "
                    "an operation, operands, or result."
                ),
                suggested_followup=(
                    f"Record the calculator operation, operands, and result on finding "
                    f"{finding.finding_id}."
                ),
            )
        )
        return issues
    if operation not in REGISTERED_CALCULATOR_OPERATIONS:
        issues.append(
            _issue(
                key_parts=("calculation_operation", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Calculation {calc_label} uses unsupported operation {record.operation!r}."
                ),
                suggested_followup="Use a registered calculator operation.",
            )
        )
        return issues
    missing = [
        name
        for name in _REQUIRED_OPERANDS.get(operation, ())
        if not str(record.input_values.get(name, "")).strip()
    ]
    if missing:
        issues.append(
            _issue(
                key_parts=("calculation_operands", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Calculation {calc_label} on finding {finding.finding_id} is missing "
                    f"operands {missing}."
                ),
                suggested_followup="Record every required operand for the calculator operation.",
            )
        )
        return issues
    currency = (record.currency or "").strip()
    if currency and (len(currency) != 3 or not currency.isalpha()):
        issues.append(
            _issue(
                key_parts=("calculation_currency", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Calculation {calc_label} has invalid currency {record.currency!r}."
                ),
                suggested_followup="Record a 3-letter currency code or leave currency empty.",
            )
        )
    try:
        computed = _CALCULATOR.compute(operation, dict(record.input_values))
    except (CalculatorError, KeyError, TypeError, ValueError) as exc:
        issues.append(
            _issue(
                key_parts=("calculation", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=f"Calculation {record.operation!r} could not be reproduced: {exc}.",
                suggested_followup=(
                    "Recompute using the deterministic calculator and original inputs."
                ),
            )
        )
        return issues
    if not calculation_results_match(record.result, computed.result):
        issues.append(
            _issue(
                key_parts=("calculation_mismatch", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Recorded calculation result {record.result!r} on finding "
                    f"{finding.finding_id} does not match the deterministic result "
                    f"{computed.result!r}."
                ),
                suggested_followup="Replace the recorded result with the calculator output.",
            )
        )
    recorded_unit = (record.unit or "").strip()
    computed_unit = (computed.unit or "").strip()
    if recorded_unit and computed_unit and recorded_unit.lower() != computed_unit.lower():
        issues.append(
            _issue(
                key_parts=("calculation_unit", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Calculation {calc_label} unit {record.unit!r} does not match "
                    f"the deterministic unit {computed.unit!r}."
                ),
                suggested_followup="Record the calculator unit for this operation.",
            )
        )
    computed_currency = (computed.currency or "").strip()
    if currency and computed_currency and currency.upper() != computed_currency.upper():
        issues.append(
            _issue(
                key_parts=("calculation_currency_mismatch", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Calculation {calc_label} currency {record.currency!r} does not match "
                    f"the deterministic currency {computed.currency!r}."
                ),
                suggested_followup="Record the calculator currency for this operation.",
            )
        )
    tool_match = _matching_calculator_result(tool_results, record)
    if tool_match is not None and not calculation_results_match(record.result, tool_match):
        issues.append(
            _issue(
                key_parts=("calculation_tool", finding.finding_id, str(index)),
                finding_id=finding.finding_id,
                rule_id=finding.rule_id or None,
                issue_type=IssueType.UNSUPPORTED_CONCLUSION,
                explanation=(
                    f"Calculation {calc_label} result {record.result!r} does not match "
                    f"the recorded calculator tool result {tool_match!r}."
                ),
                suggested_followup="Use the recorded calculator tool result for this finding.",
            )
        )
    return issues


def _matching_calculator_result(
    tool_results: list[ToolResult],
    record: CalculationRecord,
) -> str | None:
    recorded = {str(key): str(value) for key, value in record.input_values.items()}
    for item in tool_results:
        if item.name != "calculate" or not item.ok:
            continue
        payload = _parse_tool_payload(item.content)
        if payload is None:
            continue
        operation = str(payload.get("operation") or "").strip().lower()
        operands = (
            payload.get("inputs")
            or payload.get("operands")
            or payload.get("input_values")
            or {}
        )
        if operation != record.operation.strip().lower():
            continue
        if not isinstance(operands, dict):
            continue
        executed = {
            str(key): str(value)
            for key, value in operands.items()
            if value is not None and str(value) != ""
        }
        if any(executed.get(key) != value for key, value in recorded.items()):
            continue
        result = payload.get("result")
        if result is None or str(result) == "":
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
