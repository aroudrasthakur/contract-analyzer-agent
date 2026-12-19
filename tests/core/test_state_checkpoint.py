from __future__ import annotations

from contract_analysis.core.reducers import merge_findings
from contract_analysis.core.state import (
    build_checkpoint_serializer,
    initial_review_state,
)
from tests.core.conftest import make_finding


def test_checkpoint_serializer_round_trip_review_state(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    state = initial_review_state(sample_document, analysis_id="review_round_trip")
    state["findings"] = merge_findings({}, make_finding("finding_a"))
    packed = serializer.dumps_typed(state)
    restored = serializer.loads_typed(packed)
    assert restored["analysis_id"] == "review_round_trip"
    assert restored["architecture_version"] == "3"
    assert restored["document"].document_id == sample_document.document_id


def test_finding_revision_after_replay(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    state = initial_review_state(sample_document, analysis_id="analysis_history")
    state["findings"] = merge_findings(
        {},
        [
            make_finding("finding_rev"),
            make_finding("finding_rev").model_copy(update={"observation": "Revised"}),
        ],
    )
    packed = serializer.dumps_typed(state)
    restored = serializer.loads_typed(packed)
    record = restored["findings"]["finding_rev"]
    assert record.current_revision == 2
    assert record.history[0].finding.observation != record.current.observation
