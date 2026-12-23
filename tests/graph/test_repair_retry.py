"""Same-error repair retries stop after two attempts."""

from __future__ import annotations

from contract_analysis.graph.repair import (
    REPAIR_RETRY_CAP,
    clear_repair_state,
    fingerprint_repair,
    register_repair_attempt,
    validation_repair_text,
)
from contract_analysis.graph.routing import route_after_review_agent, route_after_validate
from contract_analysis.core.models import AnalysisRunStatus


def test_same_error_allows_two_repairs_then_stops() -> None:
    ctx: dict = {}
    first, exhausted = register_repair_attempt(ctx, kind="parse_error", error_text="RSK-09 missing language")
    assert exhausted is False
    assert first["repair_attempts"] == 1

    second, exhausted = register_repair_attempt(first, kind="parse_error", error_text="RSK-09 missing language")
    assert exhausted is False
    assert second["repair_attempts"] == REPAIR_RETRY_CAP

    third, exhausted = register_repair_attempt(second, kind="parse_error", error_text="RSK-09 missing language")
    assert exhausted is True
    assert third["repair_attempts"] == REPAIR_RETRY_CAP
    assert third["repair_exhausted"] is True


def test_alternating_errors_cannot_reset_the_same_error_cap() -> None:
    ctx, _ = register_repair_attempt({}, kind="validation", error_text="error_a")
    ctx, _ = register_repair_attempt(ctx, kind="validation", error_text="error_b")
    ctx, exhausted = register_repair_attempt(ctx, kind="validation", error_text="error_a")
    assert exhausted is False
    ctx, exhausted = register_repair_attempt(ctx, kind="validation", error_text="error_b")
    assert exhausted is False
    ctx, exhausted = register_repair_attempt(ctx, kind="validation", error_text="error_a")
    assert exhausted is True
    assert ctx["repair_exhausted"] is True


def test_different_error_starts_a_new_repair_count() -> None:
    ctx, _ = register_repair_attempt({}, kind="parse_error", error_text="first error")
    ctx, _ = register_repair_attempt(ctx, kind="parse_error", error_text="first error")
    nxt, exhausted = register_repair_attempt(ctx, kind="parse_error", error_text="second error")
    assert exhausted is False
    assert nxt["repair_attempts"] == 1
    assert nxt["repair_error_key"] == fingerprint_repair("parse_error", "second error")


def test_cleared_repair_state_allows_a_later_repair() -> None:
    ctx, _ = register_repair_attempt({}, kind="validation", error_text="issue_a")
    ctx, _ = register_repair_attempt(ctx, kind="validation", error_text="issue_a")
    cleared = {**ctx, **clear_repair_state()}
    nxt, exhausted = register_repair_attempt(cleared, kind="validation", error_text="issue_a")
    assert exhausted is False
    assert nxt["repair_attempts"] == 1


def test_validation_repair_text_is_stable() -> None:
    left = validation_repair_text(["b", "a"], coverage_gaps=["CMP-05"], investigation_finding_ids=["F2", "F1"])
    right = validation_repair_text(["a", "b"], coverage_gaps=["CMP-05"], investigation_finding_ids=["F1", "F2"])
    assert left == right


def test_incomplete_repair_routes_to_report() -> None:
    assert route_after_review_agent(
        {
            "run_status": AnalysisRunStatus.INCOMPLETE,
            "observability_context": {"last_review_kind": "parse_error"},
        }
    ) == "generate_report"
    assert route_after_validate(
        {
            "run_status": AnalysisRunStatus.INCOMPLETE,
            "observability_context": {"validate_route": "review_agent"},
        }
    ) == "generate_report"
