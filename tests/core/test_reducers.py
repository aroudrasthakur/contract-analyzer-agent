from __future__ import annotations

from contract_analysis.core.models import ExecutionBudget, FindingStatus, Severity
from contract_analysis.core.reducers import (
    append_unique,
    merge_budget,
    merge_findings,
    union_sorted,
)
from tests.core.conftest import make_finding


def test_merge_findings_revision_history() -> None:
    first = make_finding("f1", status=FindingStatus.CLEAR)
    second = first.model_copy(
        update={"observation": "Updated observation", "severity": Severity.LOW}
    )
    merged_once = merge_findings({}, first)
    merged_twice = merge_findings(merged_once, second)
    record = merged_twice["f1"]
    assert record.current_revision == 2
    assert len(record.history) == 1
    assert record.history[0].revision == 1
    assert record.current.observation == "Updated observation"


def test_merge_findings_idempotent() -> None:
    finding = make_finding("f1")
    once = merge_findings({}, finding)
    twice = merge_findings(once, finding)
    assert twice["f1"].current_revision == 1
    assert twice["f1"].history == []


def test_merge_findings_disjoint_ids_commute() -> None:
    f1 = make_finding("f1")
    f2 = make_finding("f2")
    left = merge_findings({}, [f1, f2])
    right = merge_findings(merge_findings({}, f2), f1)
    assert set(left) == {"f1", "f2"}
    assert set(right) == {"f1", "f2"}


def test_merge_budget_commutative() -> None:
    a = ExecutionBudget(llm_calls=3, total_retrieval_calls=5, retrieval_calls_by_task={"t1": 2})
    b = ExecutionBudget(llm_calls=7, total_retrieval_calls=4, retrieval_calls_by_task={"t1": 4, "t2": 1})
    ab = merge_budget(a, b)
    ba = merge_budget(b, a)
    assert ab == ba
    assert ab.llm_calls == 7
    assert ab.retrieval_calls_by_task["t1"] == 4
    assert ab.retrieval_calls_by_task["t2"] == 1


def test_union_sorted_and_append_unique() -> None:
    assert union_sorted(["b"], ["a", "b"]) == ["a", "b"]
    assert append_unique(["a"], ["b", "a"]) == ["a", "b"]