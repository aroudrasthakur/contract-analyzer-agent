"""Deterministic evaluation-harness tests with fictional findings and mocked APIs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contract_analysis.core.models import AnalysisRunStatus
from contract_analysis.evaluation.adjudication import (
    apply_adjudication_labels,
    build_adjudication_queue,
)
from contract_analysis.evaluation.capture import capture_review_outputs
from contract_analysis.evaluation.human_scenarios import build_scenario_decisions, load_human_scenario
from contract_analysis.evaluation.matching import match_issues
from contract_analysis.evaluation.metadata import collect_evaluation_metadata, git_metadata
from contract_analysis.evaluation.metrics import (
    extract_operational_metrics,
    measure_repeatability,
    summarize_runtime,
)
from contract_analysis.evaluation.policies import (
    expected_issues_from_key,
    load_policy,
)
from contract_analysis.evaluation.runner import compare_run_directories, run_evaluation, unique_run_dir
from contract_analysis.evaluation.scoring import score_run

DOC_ID = "ab" * 32
QUOTE_FEE = "Customer shall pay a monthly fee of $1,000.00."
QUOTE_NOTICE = "Either party may terminate on thirty (30) days' notice."
QUOTE_NOTICE_ALT = "Either party may terminate on ninety (90) days' notice."
QUOTE_EXTRA = "Notices are effective only upon acknowledgment of receipt."


def _evidence(quote: str, page: int = 1) -> dict:
    return {
        "document_id": DOC_ID,
        "page_number": page,
        "exact_quote": quote,
        "start_offset": 0,
        "end_offset": len(quote),
        "citation_match": "EXACT",
    }


def _finding(
    finding_id: str,
    *,
    title: str,
    status: str,
    quote: str,
    rule_id: str = "FIN-01",
    severity: str = "NONE",
    parties: list[str] | None = None,
    verification: str = "SUPPORTED",
) -> dict:
    if status == "RISK_IDENTIFIED" and severity == "NONE":
        severity = "MEDIUM"
    return {
        "finding_id": finding_id,
        "rule_id": rule_id,
        "rule_ids": [rule_id, "CMP-02"] if rule_id != "CMP-02" else [rule_id],
        "title": title,
        "status": status,
        "severity": severity,
        "evidence": [_evidence(quote)],
        "affected_parties": parties or ["Customer"],
        "verification_status": verification,
    }


def _issue(
    issue_id: str,
    *,
    quote: str,
    status: str,
    rule_ids: list[str] | None = None,
    severity: str = "",
    ambiguity: bool = False,
    parties: list[str] | None = None,
    document: str = "fictional.pdf",
) -> dict:
    return {
        "issue_id": issue_id,
        "document": document,
        "rule_ids": rule_ids or ["FIN-01"],
        "expected_status": status,
        "expected_severity": severity,
        "quotes": [quote],
        "genuine_ambiguity": ambiguity,
        "requires_human_review": ambiguity,
        "expected_parties": parties or ["Customer"],
        "material": True,
        "policy_scope": "original",
    }


def test_original_and_expanded_policies_stay_separate() -> None:
    original = load_policy("original")
    expanded = load_policy("expanded")
    assert original.policy_version == "original-v1"
    assert expanded.policy_version == "expanded-v1"
    assert original.expected_issue_count == 16
    assert expanded.expected_issue_count == 34
    assert original.compute_precision is False
    assert expanded.compute_precision is True
    assert original.documented_historical_baseline["not_a_new_measurement"] is True
    assert expanded.documented_historical_baseline["expanded_f1"] == 0.724


def test_matching_uses_evidence_not_titles_or_finding_ids() -> None:
    expected = [_issue("fee-issue", quote=QUOTE_FEE, status="CLEAR")]
    findings = [
        _finding(
            "generated-999",
            title="Completely different title",
            status="RISK_IDENTIFIED",
            quote=QUOTE_FEE,
        )
    ]
    result = match_issues(expected, findings)
    assert result.matches[0].matched is True
    assert result.matches[0].finding_ids == ["generated-999"]
    missed = match_issues(
        expected,
        [_finding("generated-999", title="Monthly fee stated", status="CLEAR", quote=QUOTE_NOTICE)],
    )
    assert missed.matches[0].matched is False


def test_one_issue_counts_once_across_duplicate_findings() -> None:
    expected = [_issue("notice-conflict", quote=QUOTE_NOTICE, status="AMBIGUOUS", ambiguity=True)]
    findings = [
        _finding("f1", title="Notice A", status="AMBIGUOUS", quote=QUOTE_NOTICE, rule_id="LIF-03", severity="MEDIUM"),
        _finding("f2", title="Notice B", status="AMBIGUOUS", quote=QUOTE_NOTICE, rule_id="CMP-03", severity="MEDIUM"),
    ]
    result = match_issues(expected, findings)
    assert result.matches[0].matched is True
    assert result.duplicate_finding_ids == ["f2"]
    card = score_run(
        policy=load_policy("original"),
        expected_issues=expected,
        final_findings=findings,
    )
    assert card.detected_issue_count == 1
    assert card.duplicate_finding_count == 1
    assert card.original_targeted_recall == 1.0
    assert card.reported_issue_count == 1


def test_unquoted_expected_issue_is_held_for_adjudication() -> None:
    expected = [
        {
            "issue_id": "no-quote",
            "expected_status": "MISSING",
            "quotes": [],
        }
    ]
    result = match_issues(expected, [_finding("f1", title="Missing exhibit", status="MISSING", quote=QUOTE_FEE)])
    assert result.adjudication_required is True
    assert result.matches[0].needs_adjudication is True


def test_additional_findings_are_not_automatic_false_positives() -> None:
    original = load_policy("original")
    expanded = load_policy("expanded")
    expected = [_issue("fee-issue", quote=QUOTE_FEE, status="RISK_IDENTIFIED", severity="MEDIUM")]
    findings = [
        _finding("f1", title="Fee", status="RISK_IDENTIFIED", quote=QUOTE_FEE, severity="MEDIUM"),
        _finding("f-extra", title="Notice mechanics", status="RISK_IDENTIFIED", quote=QUOTE_EXTRA, rule_id="OBL-05"),
    ]
    original_card = score_run(policy=original, expected_issues=expected, final_findings=findings)
    assert original_card.original_targeted_recall == 1.0
    assert original_card.expanded_precision is None
    assert original_card.pending_adjudication_count == 1
    assert original_card.adjudication is not None
    assert original_card.adjudication.items[0].kind == "additional_finding"
    assert original_card.adjudication.items[0].status == "PENDING"

    expanded_pending = score_run(policy=expanded, expected_issues=expected, final_findings=findings)
    assert expanded_pending.expanded_precision is None
    assert expanded_pending.scores_final is False

    labels = {"additional:f-extra": "REJECTED"}
    expanded_scored = score_run(
        policy=expanded,
        expected_issues=expected,
        final_findings=findings,
        adjudication_labels=labels,
    )
    assert expanded_scored.expanded_precision == 0.5
    assert expanded_scored.expanded_recall == 1.0
    assert expanded_scored.true_negatives_defined is False


def test_human_interpretation_change_does_not_erase_prehuman_classification() -> None:
    expected = [_issue("notice-conflict", quote=QUOTE_NOTICE, status="AMBIGUOUS", ambiguity=True)]
    pre_human = [
        _finding("f1", title="Notice", status="AMBIGUOUS", quote=QUOTE_NOTICE, rule_id="LIF-03", severity="MEDIUM")
    ]
    final = [
        _finding("f1", title="Notice", status="RISK_IDENTIFIED", quote=QUOTE_NOTICE, rule_id="LIF-03", severity="MEDIUM")
    ]
    card = score_run(
        policy=load_policy("original"),
        expected_issues=expected,
        final_findings=final,
        pre_human_findings=pre_human,
        human_review_items=[{"review_id": "review_001", "related_finding_ids": ["f1"]}],
    )
    assert card.original_targeted_recall == 1.0
    assert card.pre_human_classification_accuracy == 1.0
    assert card.exact_finding_classification == 0.0
    assert card.final_ambiguity_classification_accuracy == 0.0
    assert card.genuine_ambiguity_detection == 1.0
    assert card.human_escalation_coverage == 1.0


def test_runtime_percentiles_and_repeatability() -> None:
    summary = summarize_runtime([10.0, 20.0, 30.0, 40.0, 50.0])
    assert summary.median_seconds == 30.0
    assert summary.p95_seconds is not None
    short = summarize_runtime([10.0, 12.0])
    assert short.p95_seconds is None
    run_a = [_finding("f1", title="Fee", status="RISK_IDENTIFIED", quote=QUOTE_FEE)]
    run_b = [_finding("f9", title="Other title", status="RISK_IDENTIFIED", quote=QUOTE_FEE)]
    repeat = measure_repeatability("fictional.pdf", [run_a, run_b])
    assert repeat.identical_issue_sets is True
    assert repeat.pairwise_agreement == 1.0


def test_operational_metrics_and_association_errors() -> None:
    report = {
        "execution_metrics": {
            "llm_calls": 3,
            "tool_calls": 1,
            "input_tokens": 11,
            "output_tokens": 5,
            "validation_passes": 2,
            "active_seconds": 9.5,
            "estimated_cost_usd": 0.01,
        },
        "rule_coverage": [{"rule_id": "GEN-01", "evaluated": True}, {"rule_id": "FIN-01", "evaluated": True}],
        "financial_findings": [_finding("f1", title="Fee", status="RISK_IDENTIFIED", quote=QUOTE_FEE)],
    }
    state = {
        "human_review_items": {"review_001": {"review_id": "review_001", "related_finding_ids": ["missing"]}},
        "human_decisions": {"review_001": {"review_id": "review_001", "decision_type": "LEAVE_UNRESOLVED"}},
        "verification_results": {"f1": {"finding_id": "f1"}},
        "validation_issues": {"v1": {"issue_id": "v1"}},
        "findings": {"f1": {"current": report["financial_findings"][0]}},
    }
    metrics = extract_operational_metrics(
        report,
        state=state,
        public_metrics={"cached_input_tokens": 2, "reasoning_tokens": 4, "correction_calls": 1},
    )
    assert metrics["llm_calls"] == 3
    assert metrics["cached_input_tokens"] == 2
    assert metrics["reasoning_tokens"] == 4
    assert metrics["rule_coverage"] == 1.0
    assert metrics["validation_failures"] == 1
    assert metrics["state_association_errors"]


def test_evaluation_metadata_hashes_production_files_without_modifying_them() -> None:
    before = git_metadata()
    metadata = collect_evaluation_metadata(
        model="gpt-5.4-mini",
        reasoning_effort="low",
        human_decision_scenario="leave_unresolved",
        evaluation_policy_version="original-v1",
    )
    after = git_metadata()
    assert metadata["model"] == "gpt-5.4-mini"
    assert metadata["reasoning_effort"] == "low"
    assert metadata["reviewer_prompt_hash"]
    assert metadata["rulebook_hash"]
    assert metadata["schema_fingerprint"]
    assert metadata["human_decision_scenario"] == "leave_unresolved"
    assert metadata["evaluation_policy_version"] == "original-v1"
    assert before["git_commit"] == after["git_commit"]


def test_human_scenario_leave_unresolved_and_accept_first() -> None:
    pending = [
        {
            "review_id": "review_001",
            "related_rule_ids": ["LIF-03"],
            "alternative_interpretations": ["Thirty days governs.", "Ninety days governs."],
            "evidence": [_evidence(QUOTE_NOTICE)],
        }
    ]
    leave = build_scenario_decisions(load_human_scenario("leave_unresolved"), pending)
    assert leave[0]["decision_type"] == "LEAVE_UNRESOLVED"
    assert leave[0]["review_id"] == "review_001"
    accept = build_scenario_decisions(load_human_scenario("accept_first_listed"), pending)
    assert accept[0]["decision_type"] == "ACCEPT_INTERPRETATION"
    assert accept[0]["selected_interpretation"] == "Thirty days governs."
    stopped = build_scenario_decisions(load_human_scenario("non_interactive"), pending)
    assert stopped == []


def test_capture_preserves_initial_and_unresolved_outputs() -> None:
    initial = _finding("f1", title="Notice", status="AMBIGUOUS", quote=QUOTE_NOTICE, severity="MEDIUM")
    final = _finding("f1", title="Notice", status="RISK_IDENTIFIED", quote=QUOTE_NOTICE, severity="MEDIUM")
    start_state = {
        "run_status": AnalysisRunStatus.AWAITING_HUMAN,
        "findings": {
            "f1": {
                "current": initial,
                "history": [{"revision": 1, "finding": initial}],
            }
        },
        "human_review_items": {"review_001": {"review_id": "review_001", "related_finding_ids": ["f1"]}},
    }
    final_state = {
        "run_status": AnalysisRunStatus.COMPLETE,
        "findings": {"f1": {"current": final, "history": [{"revision": 1, "finding": initial}]}},
        "human_decisions": {"review_001": {"review_id": "review_001", "decision_type": "LEAVE_UNRESOLVED"}},
        "final_report": {"financial_findings": [final]},
    }
    captured = capture_review_outputs(start_state=start_state, final_state=final_state, awaiting_human=True)
    assert captured["pre_human_findings"][0]["status"] == "AMBIGUOUS"
    assert captured["final_findings"][0]["status"] == "RISK_IDENTIFIED"
    assert captured["deliberately_unresolved_review_ids"] == ["review_001"]


def test_golden_key_loader_does_not_invent_issues() -> None:
    assert expected_issues_from_key(None, policy_id="original") == []
    key = {
        "original_issues": [_issue("fee-issue", quote=QUOTE_FEE, status="CLEAR")],
        "supplemental_issues": [
            {
                **_issue("notice-extra", quote=QUOTE_EXTRA, status="RISK_IDENTIFIED"),
                "policy_scope": "expanded",
            }
        ],
    }
    original = expected_issues_from_key(key, policy_id="original")
    expanded = expected_issues_from_key(key, policy_id="expanded")
    assert [item.issue_id for item in original] == ["fee-issue"]
    assert {item.issue_id for item in expanded} >= {"notice-extra"}


def test_unique_run_directories_do_not_overwrite(tmp_path: Path) -> None:
    first = unique_run_dir(tmp_path, run_id="eval-fixed")
    second = unique_run_dir(tmp_path, run_id="eval-fixed")
    assert first != second
    assert first.is_dir() and second.is_dir()


@pytest.mark.asyncio
async def test_runner_uses_public_entry_points_and_mocks_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    pdf = dataset / "fictional.pdf"
    pdf.write_bytes(b"%PDF-fictional-eval")
    digest = __import__("hashlib").sha256(pdf.read_bytes()).hexdigest()
    (dataset / "manifest.json").write_text(
        json.dumps({"dataset": "fictional", "version": "1.0", "contracts": [{"file": "fictional.pdf", "sha256": digest}]}),
        encoding="utf-8",
    )
    finding = _finding("f1", title="Notice", status="AMBIGUOUS", quote=QUOTE_NOTICE, severity="MEDIUM")
    calls = {"start": 0, "resume": 0}

    async def fake_start(**kwargs):
        calls["start"] += 1
        assert kwargs["analysis_id"].startswith("eval-fictional-r")
        return {
            "analysis_id": kwargs["analysis_id"],
            "run_status": AnalysisRunStatus.AWAITING_HUMAN,
            "findings": {"f1": {"current": finding, "history": []}},
            "human_review_items": {
                "review_001": {
                    "review_id": "review_001",
                    "related_finding_ids": ["f1"],
                    "related_rule_ids": ["LIF-03"],
                    "alternative_interpretations": ["Thirty days governs."],
                    "evidence": [_evidence(QUOTE_NOTICE)],
                }
            },
        }

    async def fake_resume(analysis_id, decisions, **kwargs):
        calls["resume"] += 1
        assert decisions[0]["decision_type"] == "LEAVE_UNRESOLVED"
        return {
            "analysis_id": analysis_id,
            "run_status": AnalysisRunStatus.COMPLETE,
            "findings": {"f1": {"current": finding, "history": []}},
            "human_decisions": {
                "review_001": {"review_id": "review_001", "decision_type": "LEAVE_UNRESOLVED"}
            },
            "final_report": {
                "financial_findings": [finding],
                "execution_metrics": {"llm_calls": 1, "tool_calls": 0, "active_seconds": 1.5, "input_tokens": 3, "output_tokens": 2},
                "rule_coverage": [{"rule_id": "GEN-01", "evaluated": True}],
                "overall_analysis_status": "COMPLETE_WITH_UNRESOLVED_ISSUES",
            },
        }

    async def fake_pending(analysis_id, **kwargs):
        return [
            {
                "review_id": "review_001",
                "related_finding_ids": ["f1"],
                "related_rule_ids": ["LIF-03"],
                "alternative_interpretations": ["Thirty days governs."],
                "evidence": [_evidence(QUOTE_NOTICE)],
            }
        ]

    async def fake_metrics(analysis_id, **kwargs):
        return {"llm_calls": 1, "tool_calls": 0, "active_execution_seconds": 1.5}

    result = await run_evaluation(
        output_root=tmp_path / "runs",
        contracts=["fictional.pdf"],
        repeats=2,
        dataset_dir=dataset,
        human_scenario="leave_unresolved",
        policy_name="original",
        start_fn=fake_start,
        resume_fn=fake_resume,
        pending_fn=fake_pending,
        metrics_fn=fake_metrics,
        api_key="sk-test-eval",
        run_id="eval-mock",
    )
    assert calls["start"] == 2
    assert calls["resume"] == 2
    assert Path(result["run_dir"]).is_dir()
    sessions = result["sessions"]
    assert len(sessions) == 2
    assert sessions[0]["analysis_id"] != sessions[1]["analysis_id"]
    assert sessions[0]["human_decision_scenario"] == "leave_unresolved"
    assert sessions[0]["capture"]["pre_human_findings"]
    compared = compare_run_directories([Path(result["run_dir"])])
    assert compared["run_count"] == 1


def test_adjudication_labels_remain_human_ground_truth() -> None:
    findings = [_finding("f-extra", title="Extra", status="RISK_IDENTIFIED", quote=QUOTE_EXTRA)]
    match = match_issues([_issue("fee-issue", quote=QUOTE_FEE, status="CLEAR")], findings)
    queue = build_adjudication_queue(match, findings)
    updated = apply_adjudication_labels(queue, {"additional:f-extra": {"status": "SUPPORTED", "notes": "Valid extra."}})
    assert updated.items[0].status == "SUPPORTED"
    assert updated.items[0].label_source == "human_adjudication"
    assert updated.items[0].provisional is False
