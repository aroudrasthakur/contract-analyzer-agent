"""Compile the architecture-v2 single-reviewer LangGraph workflow."""

from __future__ import annotations

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from contract_analysis.core.state import ReviewState
from contract_analysis.graph.nodes import (
    execute_tools_node,
    generate_report_node,
    human_review_interrupt_node,
    initialize_review_node,
    load_validated_cache_node,
    lookup_validated_cache_node,
    parse_document_node,
    prepare_human_review_node,
    record_human_decisions_node,
    review_agent_node,
    validate_review_node,
)
from contract_analysis.graph.routing import (
    route_after_cache_load,
    route_after_cache_lookup,
    route_after_human_decisions,
    route_after_initialize,
    route_after_parse,
    route_after_prepare,
    route_after_review_agent,
    route_after_validate,
)

REVIEW_GRAPH_NODES = (
    "parse_document",
    "initialize_review",
    "lookup_validated_cache",
    "load_validated_cache",
    "review_agent",
    "execute_tools",
    "validate_review",
    "prepare_human_review",
    "human_review_interrupt",
    "record_human_decisions",
    "generate_report",
)


def compile_review_graph(checkpointer: AsyncSqliteSaver | None = None):
    """Compile the single-reviewer graph with optional cache lookup and a checkpointer."""
    graph = StateGraph(ReviewState)
    graph.add_node("parse_document", parse_document_node)
    graph.add_node("initialize_review", initialize_review_node)
    graph.add_node("lookup_validated_cache", lookup_validated_cache_node)
    graph.add_node("load_validated_cache", load_validated_cache_node)
    graph.add_node("review_agent", review_agent_node)
    graph.add_node("execute_tools", execute_tools_node)
    graph.add_node("validate_review", validate_review_node)
    graph.add_node("prepare_human_review", prepare_human_review_node)
    graph.add_node("human_review_interrupt", human_review_interrupt_node)
    graph.add_node("record_human_decisions", record_human_decisions_node)
    graph.add_node("generate_report", generate_report_node)

    graph.add_edge(START, "parse_document")
    graph.add_conditional_edges("parse_document", route_after_parse)
    graph.add_conditional_edges("initialize_review", route_after_initialize)
    graph.add_conditional_edges("lookup_validated_cache", route_after_cache_lookup)
    graph.add_conditional_edges("load_validated_cache", route_after_cache_load)
    graph.add_conditional_edges("review_agent", route_after_review_agent)
    graph.add_edge("execute_tools", "review_agent")
    graph.add_conditional_edges("validate_review", route_after_validate)
    graph.add_conditional_edges("prepare_human_review", route_after_prepare)
    graph.add_edge("human_review_interrupt", "record_human_decisions")
    graph.add_conditional_edges("record_human_decisions", route_after_human_decisions)
    graph.add_edge("generate_report", END)
    return graph.compile(checkpointer=checkpointer)
