"""Budget estimation and cost optimization tool (INR only)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional


def estimate_budget(
    transport_cost: float,
    hotel_cost_per_night: float,
    nights: int,
    daily_food_cost: float = 800.0,
    activities_cost: float = 1500.0,
    buffer_ratio: float = 0.10,
    target_budget: Optional[float] = None,
    currency: str = "INR",
) -> Dict[str, Any]:
    """Calculate itemized trip budget breakdown and optimization suggestions in INR."""
    norm_currency = (currency or "INR").strip().upper()
    if norm_currency != "INR":
        return {
            "tool_name": "budget_estimator",
            "mocked": True,
            "status": "error",
            "currency": norm_currency,
            "error": f"Unsupported currency '{norm_currency}'. Only INR is supported.",
        }

    try:
        t_cost = float(transport_cost)
        h_cost = float(hotel_cost_per_night)
        n_nights = int(nights)
        f_cost = float(daily_food_cost)
        a_cost = float(activities_cost)
        b_ratio = float(buffer_ratio)
        t_budget = float(target_budget) if target_budget is not None else None
    except (TypeError, ValueError):
        return {
            "tool_name": "budget_estimator",
            "mocked": True,
            "status": "error",
            "currency": norm_currency,
            "error": "Numeric budget inputs are required.",
        }

    numeric_checks = [t_cost, h_cost, f_cost, a_cost, b_ratio]
    if t_budget is not None:
        numeric_checks.append(t_budget)

    if any(math.isnan(v) or math.isinf(v) or v < 0 for v in numeric_checks) or n_nights < 0:
        return {
            "tool_name": "budget_estimator",
            "mocked": True,
            "status": "error",
            "currency": norm_currency,
            "error": "Costs, nights, buffer_ratio, and target_budget must be non-negative and finite.",
        }

    transport = round(t_cost, 2)
    accommodation = round(h_cost * n_nights, 2)
    food = round(f_cost * max(1, n_nights), 2)
    activities = round(a_cost, 2)
    subtotal = transport + accommodation + food + activities
    buffer = round(subtotal * b_ratio, 2)
    total = round(subtotal + buffer, 2)

    if t_budget is not None:
        rounded_target: Optional[float] = round(t_budget, 2)
        within_budget = total <= rounded_target
        delta_from_budget = round(rounded_target - total, 2)
    else:
        rounded_target = None
        within_budget = True
        delta_from_budget = 0.0

    suggestions: List[str] = []
    if rounded_target is not None and not within_budget:
        overage = round(total - rounded_target, 2)
        suggestions.append(
            f"Estimated total ({total:.2f} {norm_currency}) exceeds target budget "
            f"({rounded_target:.2f} {norm_currency}) by {overage:.2f} {norm_currency}."
        )
        if transport > total * 0.35:
            suggestions.append(
                "Switch from air travel or private cab to overnight Volvo AC bus or rail to cut transport cost."
            )
        if accommodation > total * 0.35:
            suggestions.append(
                "Opt for a hostel dorm or value budget hotel instead of boutique/resort stays."
            )
        if activities > 0:
            suggestions.append(
                "Prioritize free scenic viewpoints, trails, and temples over high-fee guided excursions."
            )
        if food > total * 0.25:
            suggestions.append(
                "Mix local dhabas and casual vegetarian cafes with sit-down dining to reduce meal spend."
            )
    else:
        if rounded_target is not None:
            suggestions.append(
                f"Plan fits within target budget with {delta_from_budget:.2f} {norm_currency} headroom."
            )
        if b_ratio < 0.10:
            suggestions.append(
                "Consider keeping at least a 10% contingency buffer for local transfers or weather delays."
            )

    return {
        "tool_name": "budget_estimator",
        "mocked": True,
        "status": "ok",
        "currency": norm_currency,
        "nights": n_nights,
        "transport": transport,
        "accommodation": accommodation,
        "food": food,
        "activities": activities,
        "buffer": buffer,
        "total": total,
        "target_budget": rounded_target,
        "within_budget": within_budget,
        "delta_from_budget": delta_from_budget,
        "optimization_suggestions": suggestions,
    }
