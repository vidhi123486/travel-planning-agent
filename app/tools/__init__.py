"""Travel tools package exporting 7 independent tools and dynamic tool selection."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from app.tools.budget_estimator import estimate_budget
from app.tools.flight_search import search_flights, search_transport
from app.tools.food import recommend_food
from app.tools.hotel_search import search_hotels
from app.tools.maps_distance import calculate_distance
from app.tools.places import search_places
from app.tools.weather import get_weather_forecast

TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "flight_search": search_transport,
    "hotel_search": search_hotels,
    "weather": get_weather_forecast,
    "places": search_places,
    "food": recommend_food,
    "maps_distance": calculate_distance,
    "budget_estimator": estimate_budget,
}

def select_tools_for_intent(
    intent: str,
    message: str = "",
    currency: str = "INR",
) -> List[str]:
    """Select the minimal set of tools appropriate for the parsed user intent."""
    norm_intent = (intent or "").strip().lower()
    msg = (message or "").strip()

    if norm_intent in ("clarification_needed", "hitl_approval", "hitl_rejected"):
        return []

    if norm_intent == "semantic_search":
        return ["places", "weather"]

    if norm_intent == "budget_query":
        return ["budget_estimator"]

    if norm_intent == "weather_query":
        return ["weather"]

    if norm_intent == "food_query":
        return ["food"]

    if norm_intent in ("trip_planning", "replan"):
        return [
            "flight_search",
            "hotel_search",
            "maps_distance",
            "weather",
            "places",
            "food",
            "budget_estimator",
        ]

    # Safe fallback for any unrecognized intent
    lowered = msg.lower()
    if any(k in lowered for k in ("weather", "forecast", "temperature", "rain", "climate")):
        return ["weather"]
    if any(k in lowered for k in ("food", "restaurant", "eat", "vegan", "jain", "vegetarian")):
        return ["food"]
    if any(k in lowered for k in ("budget", "estimate", "cost", "currency")):
        return ["budget_estimator"]
    return ["places", "weather"]


__all__ = [
    "TOOL_REGISTRY",
    "calculate_distance",
    "estimate_budget",
    "get_weather_forecast",
    "recommend_food",
    "search_flights",
    "search_hotels",
    "search_places",
    "search_transport",
    "select_tools_for_intent",
]
