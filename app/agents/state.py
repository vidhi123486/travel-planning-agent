"""LangGraph state schema for the multi-agent travel planner."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class TravelAgentState(TypedDict, total=False):
    """Shared state passed across LangGraph travel planning nodes."""

    # Request & context
    user_id: str
    session_id: str
    trip_id: str
    message: str
    approve_plan: Optional[bool]
    user_preferences: Dict[str, Any]
    recent_messages: List[Dict[str, Any]]
    existing_trip: Optional[Dict[str, Any]]

    # Parsed intent & slots
    intent: str
    origin: Optional[str]
    destination: Optional[str]
    days: Optional[int]
    budget: Optional[float]
    currency: str
    travel_dates: Optional[str]
    travel_styles: List[str]
    dietary_restrictions: List[str]
    accommodation_types: List[str]
    extracted_preferences: Dict[str, Any]

    # Execution & tool data
    tools_to_run: List[str]
    tools_used: List[str]
    rag_citations: List[Dict[str, Any]]
    transport_options: List[Dict[str, Any]]
    accommodation_options: List[Dict[str, Any]]
    weather_advisory: Dict[str, Any]
    places_found: List[Dict[str, Any]]
    places_provider: Optional[str]
    food_recommendations: List[Dict[str, Any]]
    distance_info: Dict[str, Any]
    travel_tips: List[str]

    # Plan, reflection & HITL
    itinerary: List[Dict[str, Any]]
    budget_breakdown: Dict[str, Any]
    reflection_notes: List[str]
    replan_count: int
    max_replan_iterations: int
    constraint_passed: bool
    should_replan: bool
    requires_hitl: bool
    hitl_prompt: Optional[str]
    status: str
    assistant_message: str
