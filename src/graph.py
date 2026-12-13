from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (
    analyze_market_node,
    clarify_node,
    fetch_postings_node,
    generate_brief_node,
    intake_node,
    plan_search_node,
    route_after_fetch,
    route_after_intake,
)
from src.state import AgentState


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_postings", fetch_postings_node)
    builder.add_node("analyze_market", analyze_market_node)
    builder.add_node("generate_brief", generate_brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_edge("plan_search", "fetch_postings")
    builder.add_conditional_edges(
        "fetch_postings",
        route_after_fetch,
        {"plan_search": "plan_search", "analyze_market": "analyze_market"},
    )
    builder.add_edge("analyze_market", "generate_brief")
    builder.add_edge("generate_brief", END)

    memory = MemorySaver()
    return builder.compile(checkpointer=memory)