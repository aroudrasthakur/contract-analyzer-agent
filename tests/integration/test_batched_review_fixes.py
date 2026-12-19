"""Offline regressions for bounded recovery and evidence/financial checks."""
from copy import deepcopy
from decimal import Decimal

import pytest

from contract_analysis.agents.review_parse import canonical_finding_id, semantic_verdict
from contract_analysis.core.models import (
    AnalysisRunStatus, Document, Evidence, ExtractionStatus, Finding,
    FindingStatus, Page, Severity, Verdict,
)
from contract_analysis.validation.financial import detect_recurring_fee_discrepancy
from contract_analysis.validation.objective import parse_money
from tests.integration.review_helpers import (
    batch_repair_payloads, complete_review_payload, targeted_repair_payload,
)
from tests.integration.test_provider_repair_regressions import run, schema_name

DOC_ID = "a" * 64


def document(text):
    return Document(document_id=DOC_ID, filename="test.pdf", page_count=1,
                    pages=[Page(page_number=1, text=text, extraction_status=ExtractionStatus.COMPLETE)])


def evidence(text, offset=0):
    return Evidence(document_id=DOC_ID, page_number=1, exact_quote=text,
                    start_offset=offset, end_offset=offset + len(text))


def test_ungrouped_amount_and_connected_fee_discrepancy():
    assert parse_money("USD 204000") == (Decimal("204000"), "USD")
    finding = detect_recurring_fee_discrepancy(document(
        "USD 8,500 per month for the 24-month initial term. The total recurring service fees shall be USD 216,000."
    ))
    assert finding is not None
    assert "204000" in finding.observation
    assert finding.related_criterion_ids == ["FIN-04-C02"]
    assert finding.verification_status == Verdict.SUPPORTED


@pytest.mark.parametrize("text", [
    "USD 8500 per month for the 24-month initial term. Total recurring service fees USD 204000.",
    "Support plan USD 1,000 per month. Hosting plan USD 2,000 per month for the 12-month initial term. Total recurring service fees USD 24,000.",
    "USD 8500 per month for the 24-month initial term. Total recurring service fees USD 180000. A prepayment discount applies.",
    "USD 8500 per month for the support plan. Hosting has a 24-month initial term. Total recurring service fees USD 216000.",
])
def test_no_false_positive_from_unrelated_or_modified_fee(text):
    assert detect_recurring_fee_discrepancy(document(text)) is None


def test_grounded_quotes_alone_do_not_establish_semantic_support():
    finding = Finding(finding_id="risk", rule_id="FIN-04", title="Contradictory payment terms",
                      observation="Inconsistent deadlines", status=FindingStatus.AMBIGUOUS,
                      severity=Severity.MEDIUM, reasoning="Two quotes",
                      evidence=[evidence("The parties sign below.")],
                      conflicting_evidence=[evidence("The address is on page 1.", 50)])
    assert semantic_verdict(finding)[0] == Verdict.UNSUPPORTED


def test_named_missing_artifact_requires_named_reference():
    finding = Finding(finding_id="missing", rule_id="CMP-04", title="Missing Exhibit C",
                      observation="The attachment is missing", status=FindingStatus.MISSING,
                      severity=Severity.MEDIUM, reasoning="The contract references exhibits",
                      evidence=[evidence("All referenced exhibits are incorporated.")],
                      semantic_support_verdict=Verdict.SUPPORTED,
                      semantic_support_reason="A specific required attachment was not supplied.")
    assert semantic_verdict(finding)[0] == Verdict.UNSUPPORTED
    quote = "Exhibit A and Exhibit C are incorporated."
    finding = finding.model_copy(update={"evidence": [evidence(quote)]})
    assert semantic_verdict(finding)[0] == Verdict.SUPPORTED
    supplied = document(quote + "\nExhibit C:\nSecurity requirements.")
    assert semantic_verdict(finding, supplied)[0] == Verdict.PARTIALLY_SUPPORTED


def test_canonical_identity_distinguishes_separate_issues_and_deduplicates_named_artifacts():
    fields = dict(rule_ids=["FIN-04"], criterion_ids=["FIN-04-C02"],
                  status="RISK_IDENTIFIED", title="Inconsistent totals", observation="Mismatch")
    a = canonical_finding_id(DOC_ID, **fields, evidence=[evidence("USD 100")])
    b = canonical_finding_id(DOC_ID, **fields, evidence=[evidence("USD 200", 50)])
    assert a != b
    first = canonical_finding_id(DOC_ID, rule_ids=["CMP-04"], criterion_ids=["CMP-04-C01"],
                                 status="MISSING", title="Missing Exhibit C", observation="Missing")
    second = canonical_finding_id(DOC_ID, rule_ids=["FIN-04"], criterion_ids=["FIN-04-C02"],
                                  status="MISSING", title="Exhibit C omitted", observation="Missing")
    assert first == second


@pytest.mark.asyncio
async def test_large_coverage_gap_is_recovered_in_scoped_calls(tmp_path):
    original = complete_review_payload()
    initial = deepcopy(original)
    groups = initial["rulebook_assessments"]
    initial["rulebook_assessments"] = groups[:1]
    rows = [row for group in groups[1:] for row in group["criterion_assessments"]]
    repairs = batch_repair_payloads(targeted_repair_payload(
        missing_criterion_assessments=rows, evidence=original["evidence"]))
    assert len(repairs) >= 3
    assert all(len(batch["missing_criterion_assessments"]) <= 32 for batch in repairs)
    state, calls = await run(tmp_path, initial, *repairs)
    assert state["run_status"] == AnalysisRunStatus.COMPLETE
    assert not state["final_report"].incomplete_coverage
    assert len(calls) == len(repairs) + 1
    assert schema_name(calls[0]) == "ReviewResponse"
    assert all(schema_name(call) == "TargetedReviewResponse" for call in calls[1:])
    # Repair queries are rebuilt instead of accumulating previous large responses.
    assert max(len(call["messages"]) for call in calls) <= 4
    assert max(sum(len(msg.get("content") or "") for msg in call["messages"]) for call in calls) < 60000
