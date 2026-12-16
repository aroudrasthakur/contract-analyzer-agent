from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from contract_analysis.core.state import (
    AnalysisState,
    build_checkpoint_serializer,
    initial_state,
)
from tests.core.conftest import make_finding


def test_checkpoint_serializer_round_trip(sample_document) -> None:
    serializer = build_checkpoint_serializer()
    state = initial_state(sample_document, analysis_id="analysis_round_trip")
    state["findings"] = merge_findings_fixture()
    packed = serializer.dumps_typed(state)
    restored = serializer.loads_typed(packed)
    assert restored["analysis_id"] == "analysis_round_trip"
    assert restored["document"].document_id == sample_document.document_id


def merge_findings_fixture():
    from contract_analysis.core.reducers import merge_findings

    return merge_findings({}, make_finding("finding_a"))


def test_send_fanout_checkpoint_merge(sample_document) -> None:
    from langgraph.graph.state import CompiledStateGraph

    def dispatch(_: AnalysisState) -> list[Send]:
        return [
            Send("emit_finding", {"finding": make_finding("finding_1")}),
            Send("emit_finding", {"finding": make_finding("finding_2")}),
            Send("emit_finding", {"finding": make_finding("finding_3")}),
        ]

    def emit_finding(state: dict) -> dict:
        return {"findings": state["finding"]}

    builder = StateGraph(AnalysisState)
    builder.add_node("emit_finding", emit_finding)
    builder.add_conditional_edges(START, dispatch, ["emit_finding"])
    builder.add_edge("emit_finding", END)

    serializer = build_checkpoint_serializer()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        checkpointer = SqliteSaver(conn, serde=serializer)
        graph: CompiledStateGraph = builder.compile(checkpointer=checkpointer)
        config = {"configurable": {"thread_id": "parallel-findings"}}
        base = initial_state(sample_document, analysis_id="analysis_parallel")
        result = graph.invoke(base, config)
        assert set(result["findings"]) == {
            "finding_1",
            "finding_2",
            "finding_3",
        }
        snapshot = graph.get_state(config)
        assert snapshot.values is not None
        assert len(snapshot.values["findings"]) == 3
    finally:
        conn.close()


def test_finding_revision_after_replay(sample_document) -> None:
    from contract_analysis.core.reducers import merge_findings

    serializer = build_checkpoint_serializer()
    state = initial_state(sample_document, analysis_id="analysis_history")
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