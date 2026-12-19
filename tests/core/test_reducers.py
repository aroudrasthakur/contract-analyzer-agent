from __future__ import annotations

from contract_analysis.core.models import FindingStatus, Severity
from contract_analysis.core.reducers import append_unique, merge_findings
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


def test_append_unique() -> None:
    assert append_unique(["a"], ["b", "a"]) == ["a", "b"]
