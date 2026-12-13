"""LangGraph workflow assembly and async execution entrypoint."""

from __future__ import annotations

from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from app.agents.nodes import (
    experiences_node,
    optimizer_node,
    reflection_node,
    research_node,
    supervisor_node,
    transport_stay_node,
)
from app.agents.state import TravelAgentState

_TRANSPORT_STAY_TOOLS = ("flight_search", "hotel_search", "maps_distance")
_EXPERIENCE_TOOLS = ("weather", "places", "food")


def _route_after_supervisor(state: TravelAgentState) -> str:
    """Route HITL gates directly to END; otherwise continue to research."""
    if state.get("intent") in ("hitl_approval", "hitl_rejected", "clarification_needed"):
        return END
    return "research"


def _route_after_research(state: TravelAgentState) -> str:
    """Route dynamically based on selected tools and intent."""
    tools_to_run = state.get("tools_to_run") or []
    if any(tool in tools_to_run for tool in _TRANSPORT_STAY_TOOLS):
        return "transport_stay"
    if state.get("intent") == "budget_query" and not any(
        tool in tools_to_run for tool in _EXPERIENCE_TOOLS
    ):
        return "optimizer"
    if any(tool in tools_to_run for tool in _EXPERIENCE_TOOLS):
        return "experiences"
    return "optimizer"


def _route_after_reflection(state: TravelAgentState) -> str:
    """Loop back to optimizer ONLY when should_replan is explicitly True."""
    if state.get("should_replan") is True:
        return "optimizer"
    return END


def build_travel_graph() -> Any:
    """Build and compile the multi-agent travel planning StateGraph."""
    builder = StateGraph(TravelAgentState)

    builder.add_node("supervisor", supervisor_node)
    builder.add_node("research", research_node)
    builder.add_node("transport_stay", transport_stay_node)
    builder.add_node("experiences", experiences_node)
    builder.add_node("optimizer", optimizer_node)
    builder.add_node("reflection", reflection_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        {
            END: END,
            "research": "research",
        },
    )
    builder.add_conditional_edges(
        "research",
        _route_after_research,
        {
            "transport_stay": "transport_stay",
            "experiences": "experiences",
            "optimizer": "optimizer",
        },
    )
    builder.add_edge("transport_stay", "experiences")
    builder.add_edge("experiences", "optimizer")
    builder.add_edge("optimizer", "reflection")
    builder.add_conditional_edges(
        "reflection",
        _route_after_reflection,
        {
            "optimizer": "optimizer",
            END: END,
        },
    )

    return builder.compile()


async def run_travel_agent(initial_state: Dict[str, Any]) -> TravelAgentState:
    """Execute the compiled travel planning graph asynchronously."""
    graph = build_travel_graph()
    result = await graph.ainvoke(initial_state, config={"recursion_limit": 25})
    return result
