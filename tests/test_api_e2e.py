"""End-to-end REST API tests covering health, ingestion, error codes, and 5+ E2E scenarios."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pytest
from fastapi.testclient import TestClient
from httpx import AsyncClient


def test_lifespan_health_and_docs(sync_client: TestClient) -> None:
    health_resp = sync_client.get("/health")
    assert health_resp.status_code == 200
    body = health_resp.json()
    assert body["status"] == "ok"
    assert body["database_status"] == "ok"
    assert body["vector_store_status"] == "ok"
    assert body["kb_chunks_count"] > 0

    docs_resp = sync_client.get("/docs")
    assert docs_resp.status_code == 200
    assert "Swagger UI" in docs_resp.text or "openapi" in docs_resp.text.lower()


@pytest.mark.asyncio
async def test_kb_ingest_endpoint_success_and_validation(
    async_client: AsyncClient, tmp_path: Path
) -> None:
    custom_kb = tmp_path / "custom_kb"
    custom_kb.mkdir()
    (custom_kb / "munnar_notes.txt").write_text(
        "Munnar tea estate ridge trails offer peaceful mountain trekking.",
        encoding="utf-8",
    )

    ok_resp = await async_client.post(
        "/kb/ingest",
        json={"kb_dir": str(custom_kb), "chunk_size": 300, "chunk_overlap": 50, "reset": False},
    )
    assert ok_resp.status_code == 200
    ok_data = ok_resp.json()
    assert ok_data["status"] == "ok"
    assert ok_data["documents_processed"] == 1
    assert ok_data["chunks_indexed"] >= 1

    # Invalid chunk_size, chunk_overlap, and non-existent kb_dir -> HTTP 400
    bad_size = await async_client.post(
        "/kb/ingest", json={"chunk_size": 0, "chunk_overlap": 0}
    )
    assert bad_size.status_code == 400

    bad_overlap = await async_client.post(
        "/kb/ingest", json={"chunk_size": 100, "chunk_overlap": 100}
    )
    assert bad_overlap.status_code == 400

    missing_dir = await async_client.post(
        "/kb/ingest", json={"kb_dir": str(tmp_path / "missing_dir")}
    )
    assert missing_dir.status_code == 400


@pytest.mark.asyncio
async def test_chat_unknown_and_mismatched_trip_id_returns_404(
    async_client: AsyncClient,
) -> None:
    unknown_resp = await async_client.post(
        "/chat",
        json={
            "user_id": "u_404_check",
            "trip_id": "trip_does_not_exist",
            "message": "Update budget to 20000 INR",
        },
    )
    assert unknown_resp.status_code == 404

    unknown_approve = await async_client.post(
        "/chat",
        json={
            "user_id": "u_404_check",
            "trip_id": "trip_does_not_exist",
            "message": "approve",
            "approve_plan": True,
        },
    )
    assert unknown_approve.status_code == 404

    # Create a real trip for user_a, then attempt access as user_b -> 404
    create_resp = await async_client.post(
        "/chat",
        json={
            "user_id": "user_a_owner",
            "message": "Plan a 3-day trip from Delhi to Jaipur with budget 15000 INR",
        },
    )
    assert create_resp.status_code == 200
    trip_id = create_resp.json()["trip_id"]
    assert trip_id

    mismatch_resp = await async_client.post(
        "/chat",
        json={
            "user_id": "user_b_intruder",
            "trip_id": trip_id,
            "message": "Change budget to 12000 INR",
        },
    )
    assert mismatch_resp.status_code == 404


@pytest.mark.asyncio
async def test_scenario_1_delhi_to_manali_5day_itinerary(async_client: AsyncClient) -> None:
    """Scenario 1: Delhi -> Manali, 5 days, ₹25,000, adventure + scenic + budget hotels + vegetarian."""
    resp = await async_client.post(
        "/chat",
        json={
            "user_id": "traveler_s1",
            "message": (
                "I want to travel from Delhi to Manali for 5 days with a budget of ₹25,000. "
                "I prefer adventure activities, scenic locations, budget-friendly hotels, and vegetarian food."
            ),
        },
    )
    assert resp.status_code == 200
    data: Dict[str, Any] = resp.json()

    assert data["status"] == "draft"
    assert data["trip_id"]
    assert data["requires_hitl"] is False
    assert len(data["itinerary"]) == 5
    assert data["budget_breakdown"]["total"] <= 25000.0
    assert data["budget_breakdown"]["within_budget"] is True
    assert len(data["transport_options"]) >= 1
    assert len(data["accommodation_options"]) >= 1
    assert len(data["food_recommendations"]) >= 1
    assert all(
        "vegetarian" in [d.lower() for d in r.get("dietary_options", [])]
        for r in data["food_recommendations"]
    )
    assert len(data["citations"]) >= 1
    assert "budget_estimator" in data["tools_used"]

    # Verify persistence via GET /history
    hist_resp = await async_client.get("/history", params={"user_id": "traveler_s1"})
    assert hist_resp.status_code == 200
    hist = hist_resp.json()
    assert hist["user_id"] == "traveler_s1"
    assert "vegetarian" in [d.lower() for d in hist["preferences"]["dietary_restrictions"]]
    assert "budget hotel" in [a.lower() for a in hist["preferences"]["accommodation_types"]]
    assert len(hist["trips"]) == 1
    assert hist["trips"][0]["trip_id"] == data["trip_id"]
    assert len(hist["trips"][0]["itinerary"]) == 5
    assert len(hist["messages"]) >= 2


@pytest.mark.asyncio
async def test_scenario_2_multi_turn_preference_memory(async_client: AsyncClient) -> None:
    """Scenario 2: Preferences established in Turn 1 apply automatically in a brand-new session."""
    user_id = "traveler_s2_mem"

    turn1 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": "sess_s2_turn1",
            "message": (
                "Plan a 4-day trip from Delhi to Manali with budget 22000 INR. "
                "I am strictly vegetarian and prefer budget hotels."
            ),
        },
    )
    assert turn1.status_code == 200
    assert turn1.json()["status"] == "draft"

    # New session, same user_id, omitting vegetarian and budget hotel preferences
    turn2 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": "sess_s2_turn2",
            "message": "Plan a 3-day trip from Delhi to Jaipur under 18000 INR",
        },
    )
    assert turn2.status_code == 200
    d2 = turn2.json()
    assert d2["status"] == "draft"
    assert len(d2["itinerary"]) == 3
    assert len(d2["food_recommendations"]) >= 1
    assert all(
        "vegetarian" in [d.lower() for d in r.get("dietary_options", [])]
        for r in d2["food_recommendations"]
    )
    selected_hotel = str(d2["budget_breakdown"].get("selected_hotel", "")).lower()
    assert "budget hotel" in selected_hotel or "hostel" in selected_hotel


@pytest.mark.asyncio
async def test_scenario_3_mid_session_replanning(async_client: AsyncClient) -> None:
    """Scenario 3: Updating budget, days, or destination on an existing trip_id replans & persists."""
    user_id = "traveler_s3_replan"
    initial = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "message": "Plan a 4-day trip from Delhi to Manali with budget 25000 INR",
        },
    )
    assert initial.status_code == 200
    init_data = initial.json()
    trip_id = init_data["trip_id"]
    session_id = init_data["session_id"]

    replan = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": session_id,
            "trip_id": trip_id,
            "message": "Change destination to Rishikesh for 3 days with budget 15000 INR",
        },
    )
    assert replan.status_code == 200
    rep_data = replan.json()
    assert rep_data["trip_id"] == trip_id
    assert rep_data["status"] == "replanned"
    assert len(rep_data["itinerary"]) == 3
    assert rep_data["budget_breakdown"]["total"] <= 15000.0

    hist = await async_client.get(
        "/history", params={"user_id": user_id, "trip_id": trip_id}
    )
    assert hist.status_code == 200
    trips = hist.json()["trips"]
    assert len(trips) == 1
    assert trips[0]["destination"] == "Rishikesh"
    assert trips[0]["days"] == 3
    assert trips[0]["status"] == "replanned"


@pytest.mark.asyncio
async def test_scenario_4a_hitl_clarification_flow(async_client: AsyncClient) -> None:
    """Scenario 4a: Underspecified request triggers clarification_needed and resolves on follow-up."""
    user_id = "traveler_s4a_clarify"
    turn1 = await async_client.post(
        "/chat",
        json={"user_id": user_id, "message": "Plan a trip for me"},
    )
    assert turn1.status_code == 200
    d1 = turn1.json()
    assert d1["requires_hitl"] is True
    assert d1["status"] == "clarification_needed"
    assert d1["hitl_prompt"]
    assert d1["tools_used"] == []

    # Follow-up resolving missing destination & days on same session & trip_id
    turn2 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": d1["session_id"],
            "trip_id": d1["trip_id"],
            "message": "From Delhi to Manali for 4 days with budget 22000 INR",
        },
    )
    assert turn2.status_code == 200
    d2 = turn2.json()
    assert d2["status"] == "draft"
    assert d2["requires_hitl"] is False
    assert len(d2["itinerary"]) == 4


@pytest.mark.asyncio
async def test_scenario_4b_hitl_over_budget_approval_and_rejection(
    async_client: AsyncClient,
) -> None:
    """Scenario 4b: Over-budget plan triggers awaiting_approval; supports both approve and reject."""
    user_id = "traveler_s4b_hitl"

    # 1. Approve flow
    over1 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "message": "Plan a trip from Delhi to Manali for 5 days with budget 3000 INR",
        },
    )
    assert over1.status_code == 200
    o1 = over1.json()
    assert o1["requires_hitl"] is True
    assert o1["status"] == "awaiting_approval"
    assert o1["hitl_prompt"]
    assert o1["budget_breakdown"]["total"] > 3000.0

    approved = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": o1["session_id"],
            "trip_id": o1["trip_id"],
            "message": "Yes, go ahead and approve this plan.",
            "approve_plan": True,
        },
    )
    assert approved.status_code == 200
    app_data = approved.json()
    assert app_data["status"] == "approved"
    assert app_data["requires_hitl"] is False
    assert len(app_data["itinerary"]) == 5

    # 2. Reject flow (approve_plan=False must reject even with positive words)
    over2 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "message": "Plan a trip from Delhi to Manali for 5 days with budget 3000 INR",
        },
    )
    assert over2.status_code == 200
    o2 = over2.json()
    assert o2["status"] == "awaiting_approval"

    rejected = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": o2["session_id"],
            "trip_id": o2["trip_id"],
            "message": "Looks too expensive, reject it.",
            "approve_plan": False,
        },
    )
    assert rejected.status_code == 200
    rej_data = rejected.json()
    assert rej_data["status"] == "rejected"
    assert rej_data["requires_hitl"] is False


@pytest.mark.asyncio
async def test_scenario_5_semantic_destination_search(async_client: AsyncClient) -> None:
    """Scenario 5: Semantic search recommends peaceful mountain treks with citations, skipping booking tools."""
    resp = await async_client.post(
        "/chat",
        json={
            "user_id": "traveler_s5_semantic",
            "message": "peaceful mountain destinations with good trekking and fewer crowds",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["requires_hitl"] is False
    assert data["itinerary"] == []
    assert len(data["citations"]) >= 1
    assert "flight_search" not in data["tools_used"]
    assert "hotel_search" not in data["tools_used"]
    assert "places" in data["tools_used"]
    msg_lower = data["assistant_message"].lower()
    assert "general" not in msg_lower
    assert "**general**" not in msg_lower
    candidate_forecasts = (data.get("weather_advisory") or {}).get("candidate_forecasts") or {}
    assert "General" not in candidate_forecasts
    mountain_dests = [d for d in ("munnar", "rishikesh", "manali", "leh-ladakh", "leh") if d in msg_lower]
    assert len(mountain_dests) >= 2


@pytest.mark.asyncio
async def test_inr_only_currency_and_budget_query(async_client: AsyncClient) -> None:
    """Verify INR-only enforcement on /chat (without preferred_currency) and standalone INR budget estimation."""
    from app.api.schemas import ChatRequest

    assert "preferred_currency" not in ChatRequest.model_fields

    budget_resp = await async_client.post(
        "/chat",
        json={
            "user_id": "traveler_inr",
            "message": "Estimate budget breakdown for 4 nights hotel and transport with 20000 INR",
        },
    )
    assert budget_resp.status_code == 200
    b_data = budget_resp.json()
    assert b_data["status"] == "completed"
    assert "budget_estimator" in b_data["tools_used"]
    assert b_data["budget_breakdown"]["currency"] == "INR"
    assert b_data["budget_breakdown"]["total"] > 0

    udaipur_trip = await async_client.post(
        "/chat",
        json={
            "user_id": "traveler_inr",
            "message": "Plan a 3-day trip from Delhi to Udaipur under 18000 INR with vegetarian food",
        },
    )
    assert udaipur_trip.status_code == 200
    u_data = udaipur_trip.json()
    assert u_data["status"] == "draft"
    assert u_data["budget_breakdown"]["currency"] == "INR"
    assert u_data["budget_breakdown"]["total"] <= 18000.0
    assert len(u_data["itinerary"]) == 3


@pytest.mark.asyncio
async def test_regression_single_slot_clarification_without_trip_id(
    async_client: AsyncClient,
) -> None:
    """Regression: Turn 2 single-slot destination reply without trip_id preserves Turn 1 slots."""
    user_id = "traveler_reg_clarify"
    t1 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "message": "Plan a 5-day trip from Delhi under 25000 INR",
        },
    )
    assert t1.status_code == 200
    d1 = t1.json()
    assert d1["status"] == "clarification_needed"
    assert d1["requires_hitl"] is True

    # Follow-up on same session_id WITHOUT trip_id providing only the destination
    t2 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": d1["session_id"],
            "message": "Manali",
        },
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["status"] == "draft"
    assert d2["requires_hitl"] is False
    assert len(d2["itinerary"]) == 5
    assert d2["budget_breakdown"]["target_budget"] == 25000.0


@pytest.mark.asyncio
async def test_regression_replan_make_it_days_preserves_budget(
    async_client: AsyncClient,
) -> None:
    """Regression: Replan 'Make it 4 days instead' updates days without losing existing budget."""
    user_id = "traveler_reg_replan_days"
    t1 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "message": "Plan a 3-day trip from Delhi to Goa under 18000 INR",
        },
    )
    assert t1.status_code == 200
    d1 = t1.json()
    assert d1["status"] == "draft"
    assert len(d1["itinerary"]) == 3

    t2 = await async_client.post(
        "/chat",
        json={
            "user_id": user_id,
            "session_id": d1["session_id"],
            "trip_id": d1["trip_id"],
            "message": "Make it 4 days instead",
        },
    )
    assert t2.status_code == 200
    d2 = t2.json()
    assert d2["status"] == "replanned"
    assert len(d2["itinerary"]) == 4
    assert d2["budget_breakdown"]["target_budget"] == 18000.0


@pytest.mark.asyncio
async def test_regression_fx_errors_and_chat_request_validation(
    async_client: AsyncClient,
) -> None:
    """Regression: FX conversion disabled (INR only) & 422 input validation."""
    fx_disabled = await async_client.post(
        "/chat",
        json={"user_id": "traveler_reg_fx", "message": "Convert 100 USD to INR"},
    )
    assert fx_disabled.status_code == 200
    assert fx_disabled.json()["budget_breakdown"]["status"] == "error"

    blank_user = await async_client.post(
        "/chat",
        json={"user_id": "   ", "message": "Hello"},
    )
    assert blank_user.status_code == 422

    blank_msg = await async_client.post(
        "/chat",
        json={"user_id": "traveler_reg_fx", "message": "   "},
    )
    assert blank_msg.status_code == 422


@pytest.mark.asyncio
async def test_regression_pune_to_udaipur_for_budget_nonveg_and_clean_weather(
    async_client: AsyncClient,
) -> None:
    """Regression: Pune origin, 'for 20000' budget, non-veg food, places_provider, and no daily_forecast."""
    resp = await async_client.post(
        "/chat",
        json={
            "user_id": "traveler_pune_udr",
            "message": "Plan a 6 day trip from Pune to Udaipur for 20000. I prefer non-veg food.",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "draft"
    assert len(data["itinerary"]) == 6
    assert len(data["transport_options"]) >= 2
    assert data["budget_breakdown"]["target_budget"] == 20000.0
    assert data["budget_breakdown"]["total"] <= 20000.0
    assert data["food_recommendations"]
    assert all(
        "non-vegetarian" in [d.lower() for d in r.get("dietary_options", [])]
        for r in data["food_recommendations"]
    )
    assert data["places_provider"] is not None
    assert "daily_forecast" not in data["weather_advisory"]
    assert any(c.get("destination") == "udaipur" for c in data["citations"])
