"""Unit tests for all 7 travel tools, live API fallbacks, and dynamic intent-based tool selection."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict

import httpx
import pytest

from app.core.config import get_settings
from app.tools import (
    TOOL_REGISTRY,
    calculate_distance,
    estimate_budget,
    get_weather_forecast,
    recommend_food,
    search_flights,
    search_hotels,
    search_places,
    search_transport,
    select_tools_for_intent,
)


def test_tool_registry_contains_all_seven_tools() -> None:
    expected = {
        "flight_search",
        "hotel_search",
        "weather",
        "places",
        "food",
        "maps_distance",
        "budget_estimator",
    }
    assert set(TOOL_REGISTRY.keys()) == expected
    assert search_flights is search_transport


class TestTransportSearch:
    def test_delhi_to_manali_realistic_bus_and_flight_options(self) -> None:
        res = search_transport("Delhi", "Manali")
        assert res["tool_name"] == "flight_search"
        assert res["mocked"] is True
        assert res["status"] == "ok"
        assert res["currency"] == "INR"
        options = res["options"]
        assert len(options) >= 4

        buses = [o for o in options if o["mode"] == "bus"]
        flights = [o for o in options if o["mode"] == "flight"]
        assert buses and flights
        assert any(1200 <= b["price_inr"] <= 1650 for b in buses)
        assert any(5200 <= f["price_inr"] <= 6800 and "KUU" in f["route"] for f in flights)
        for opt in options:
            for key in (
                "id",
                "mode",
                "carrier",
                "route",
                "departure_time",
                "arrival_time",
                "duration_hours",
                "price_inr",
                "price",
                "currency",
                "notes",
            ):
                assert key in opt

    def test_mode_filter_and_inr_only(self) -> None:
        res = search_flights("new delhi", "manali", mode="volvo", currency="INR", max_price_inr=1500)
        assert res["status"] == "ok"
        assert res["currency"] == "INR"
        assert all(o["mode"] == "bus" and o["price_inr"] <= 1500 for o in res["options"])
        assert all(o["price"] == o["price_inr"] for o in res["options"])

    def test_invalid_and_edge_inputs(self) -> None:
        assert search_transport("Atlantis", "Manali")["status"] == "not_found"
        assert search_transport("Delhi", "Delhi")["status"] == "not_found"
        assert search_transport("Delhi", "Manali", max_price_inr=-10)["status"] == "error"
        assert search_transport("Delhi", "Manali", currency="USD")["status"] == "error"
        assert search_transport("Delhi", "Manali", max_price_inr=10)["status"] == "not_found"


class TestHotelSearch:
    def test_manali_budget_hotels_and_types(self) -> None:
        res = search_hotels("Manali", nights=4, accommodation_type="budget hotel")
        assert res["tool_name"] == "hotel_search"
        assert res["mocked"] is True
        assert res["status"] == "ok"
        assert res["nights"] == 4
        assert len(res["options"]) >= 2
        for opt in res["options"]:
            assert opt["type"] == "budget hotel"
            assert opt["total_price"] == pytest.approx(opt["price_per_night"] * 4, abs=0.05)

    def test_filters_and_invalid_inputs(self) -> None:
        hostels = search_hotels("Rishikesh", nights=2, accommodation_type="hostels", currency="INR")
        assert hostels["status"] == "ok"
        assert all(h["type"] == "hostel" and h["currency"] == "INR" for h in hostels["options"])

        assert search_hotels("UnknownCity")["status"] == "not_found"
        assert search_hotels("Manali", nights=0)["status"] == "error"
        assert search_hotels("Manali", min_rating=-1)["status"] == "error"
        assert search_hotels("Manali", max_price_per_night=100)["status"] == "not_found"
        assert search_hotels("Manali", currency="USD")["status"] == "error"


class TestWeatherTool:
    @pytest.mark.parametrize(
        "dest,date_str,expected_season",
        [
            ("Manali", "2026-01-15", "winter"),
            ("Manali", "May", "summer"),
            ("Manali", "2026-08-10", "monsoon"),
            ("Munnar", "October", "autumn"),
        ],
    )
    def test_seasonal_forecast(self, dest: str, date_str: str, expected_season: str) -> None:
        res = get_weather_forecast(dest, travel_date=date_str, days=5)
        assert res["tool_name"] == "weather"
        assert res["mocked"] is True
        assert res["status"] == "ok"
        assert res["season"] == expected_season
        assert len(res["daily_forecast"]) == 5
        assert res["precipitation_risk"] in ("low", "moderate", "high")
        assert res["advisory"]
        assert len(res["packing_tips"]) >= 2

    def test_invalid_weather_inputs(self) -> None:
        assert get_weather_forecast("Manali", days=0)["status"] == "error"
        assert get_weather_forecast("Manali", days=31)["status"] == "error"
        assert get_weather_forecast("Narnia", days=3)["status"] == "not_found"

    def test_open_meteo_live_and_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _FakeResp:
            def __init__(self, payload: Dict[str, Any]) -> None:
                self._payload = payload

            def raise_for_status(self) -> None:
                return None

            def json(self) -> Dict[str, Any]:
                return self._payload

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> "_FakeClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def get(self, url: str, params: Dict[str, Any] | None = None) -> _FakeResp:
                assert "open-meteo.com" in url
                today_iso = date.today().isoformat()
                return _FakeResp(
                    {
                        "daily": {
                            "time": [today_iso, today_iso],
                            "weather_code": [2, 61],
                            "temperature_2m_min": [4.5, 3.0],
                            "temperature_2m_max": [16.0, 14.2],
                            "precipitation_probability_max": [20, 75],
                        }
                    }
                )

        monkeypatch.setenv("USE_LIVE_APIS", "true")
        get_settings.cache_clear()
        monkeypatch.setattr(httpx, "Client", _FakeClient)
        try:
            live = get_weather_forecast("Manali", days=2)
            assert live["status"] == "ok"
            assert live["mocked"] is False
            assert live["provider"] == "open-meteo"
            assert live["temp_min_c"] == 3.0
            assert live["temp_max_c"] == 16.0
            assert live["precipitation_risk"] == "high"
            assert len(live["daily_forecast"]) == 2

            # API error falls back gracefully to seasonal profile
            class _BrokenClient(_FakeClient):
                def get(self, url: str, params: Dict[str, Any] | None = None) -> _FakeResp:
                    raise httpx.ConnectError("network down")

            monkeypatch.setattr(httpx, "Client", _BrokenClient)
            fb = get_weather_forecast("Manali", days=2)
            assert fb["status"] == "ok"
            assert fb["mocked"] is True
            assert fb["provider"] == "mock_seasonal_profile"
        finally:
            monkeypatch.setenv("USE_LIVE_APIS", "false")
            get_settings.cache_clear()


class TestPlacesTool:
    def test_interest_and_crowd_filtering(self) -> None:
        res = search_places("Manali", interests=["trekking", "peaceful"], exclude_crowded=True)
        assert res["tool_name"] == "places"
        assert res["mocked"] is True
        assert res["status"] == "ok"
        places = res["places"]
        assert len(places) >= 2
        assert all(p["crowd_level"] != "high" for p in places)
        for p in places:
            for key in ("id", "name", "zone", "category", "best_slot", "opening_hours", "entry_fee_inr", "lat", "lon"):
                assert key in p

    def test_invalid_places_inputs(self) -> None:
        assert search_places("Manali", max_entry_fee_inr=-1)["status"] == "error"
        assert search_places("UnknownPlace")["status"] == "not_found"

    def test_opentripmap_live_and_fallback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _FakeResp:
            def __init__(self, payload: Any, status_code: int = 200) -> None:
                self._payload = payload
                self.status_code = status_code

            def raise_for_status(self) -> None:
                if self.status_code >= 400:
                    raise httpx.HTTPStatusError("err", request=None, response=None)  # type: ignore[arg-type]

            def json(self) -> Any:
                return self._payload

        class _FakeClient:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def __enter__(self) -> "_FakeClient":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def get(self, url: str, params: Dict[str, Any] | None = None) -> _FakeResp:
                if url.endswith("/radius"):
                    return _FakeResp(
                        [
                            {
                                "xid": "X123",
                                "name": "Beas Kund Trail",
                                "rate": 3,
                                "kinds": "natural,mountain_peaks",
                                "point": {"lat": 32.35, "lon": 77.10},
                            }
                        ]
                    )
                if "/xid/" in url:
                    return _FakeResp(
                        {
                            "address": {"town": "Manali"},
                            "wikipedia_extracts": {"text": "High-altitude alpine lake trek above Solang."},
                        }
                    )
                return _FakeResp({})

        monkeypatch.setenv("USE_LIVE_APIS", "true")
        monkeypatch.setenv("OPENTRIPMAP_API_KEY", "test_otm_key_123456")
        get_settings.cache_clear()
        monkeypatch.setattr(httpx, "Client", _FakeClient)
        try:
            live = search_places("Manali", interests=["trekking"])
            assert live["status"] == "ok"
            assert live["mocked"] is False
            assert live["provider"] == "opentripmap"
            assert live["places"][0]["name"] == "Beas Kund Trail"
            assert "alpine lake" in live["places"][0]["description"].lower()

            # API failure falls back to local catalog
            class _BrokenClient(_FakeClient):
                def get(self, url: str, params: Dict[str, Any] | None = None) -> _FakeResp:
                    raise httpx.ConnectError("network down")

            monkeypatch.setattr(httpx, "Client", _BrokenClient)
            fb = search_places("Manali", interests=["trekking"])
            assert fb["status"] == "ok"
            assert fb["mocked"] is True
            assert fb["provider"] == "mock_places_catalog"
        finally:
            monkeypatch.setenv("USE_LIVE_APIS", "false")
            monkeypatch.delenv("OPENTRIPMAP_API_KEY", raising=False)
            get_settings.cache_clear()


class TestFoodTool:
    @pytest.mark.parametrize(
        "dest,dietary",
        [
            ("Manali", ["vegetarian"]),
            ("Manali", ["veg", "jain"]),
            ("Rishikesh", ["vegan"]),
            ("Udaipur", ["vegetarian", "vegan"]),
        ],
    )
    def test_dietary_filtering(self, dest: str, dietary: list) -> None:
        res = recommend_food(dest, dietary_restrictions=dietary)
        assert res["tool_name"] == "food"
        assert res["mocked"] is True
        assert res["status"] == "ok"
        assert len(res["restaurants"]) >= 1
        expected_tokens = {"veg": "vegetarian"}.get(dietary[0], dietary[0])
        for r in res["restaurants"]:
            assert expected_tokens in [d.lower() for d in r["dietary_options"]]

    def test_unknown_city_and_unmatched_diet(self) -> None:
        assert recommend_food("Atlantis")["status"] == "not_found"
        assert recommend_food("Manali", dietary_restrictions=["keto-only"])["status"] == "not_found"
        jain_phrase = recommend_food("Jaipur", dietary_restrictions=["jain", "Jain food"], budget_tier="mid-range")
        assert jain_phrase["status"] == "ok"
        assert len(jain_phrase["restaurants"]) >= 1


class TestMapsDistanceTool:
    def test_known_corridor_and_intra_city_and_haversine(self) -> None:
        inter = calculate_distance("Delhi", "Manali", mode="road")
        assert inter["tool_name"] == "maps_distance"
        assert inter["mocked"] is True
        assert inter["status"] == "ok"
        assert inter["distance_km"] == pytest.approx(530.0)
        assert inter["duration_hours"] == pytest.approx(12.5)

        intra = calculate_distance("Old Manali", "Solang Valley", mode="road")
        assert intra["status"] == "ok"
        assert intra["distance_km"] > 0

        same = calculate_distance("Old Manali", "Old Manali")
        assert same["status"] == "ok"
        assert same["distance_km"] == pytest.approx(0.5)

        haversine = calculate_distance("Jaipur", "Goa", mode="flight")
        assert haversine["status"] == "ok"
        assert haversine["distance_km"] > 900

    def test_invalid_distance_inputs(self) -> None:
        assert calculate_distance("Delhi", "Manali", mode="teleport")["status"] == "error"
        assert calculate_distance("Atlantis", "Manali")["status"] == "not_found"


class TestBudgetEstimatorTool:
    def test_within_budget_and_over_budget_suggestions(self) -> None:
        ok = estimate_budget(
            transport_cost=2600,
            hotel_cost_per_night=1450,
            nights=4,
            daily_food_cost=600,
            activities_cost=500,
            target_budget=25000,
        )
        assert ok["tool_name"] == "budget_estimator"
        assert ok["mocked"] is True
        assert ok["status"] == "ok"
        assert ok["accommodation"] == 5800.0
        assert ok["food"] == 2400.0
        assert ok["buffer"] == pytest.approx((2600 + 5800 + 2400 + 500) * 0.10, abs=0.01)
        assert ok["within_budget"] is True
        assert ok["delta_from_budget"] > 0

        over = estimate_budget(
            transport_cost=12000,
            hotel_cost_per_night=6000,
            nights=4,
            daily_food_cost=1500,
            activities_cost=3000,
            target_budget=15000,
        )
        assert over["status"] == "ok"
        assert over["within_budget"] is False
        assert over["delta_from_budget"] < 0
        assert len(over["optimization_suggestions"]) >= 3

    def test_invalid_budget_inputs(self) -> None:
        assert estimate_budget(-100, 1000, 2)["status"] == "error"
        assert estimate_budget(100, 1000, -1)["status"] == "error"
        assert estimate_budget(100, 1000, 2, currency="USD")["status"] == "error"
        assert estimate_budget("bad", 1000, 2)["status"] == "error"  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "intent,message,currency,expected_tools,excluded_tools",
    [
        ("clarification_needed", "Plan a trip", "INR", [], ["flight_search", "hotel_search"]),
        ("hitl_approval", "yes approve", "INR", [], ["flight_search"]),
        ("hitl_rejected", "reject", "INR", [], ["hotel_search"]),
        ("semantic_search", "peaceful mountain destinations", "INR", ["places", "weather"], ["flight_search", "hotel_search", "budget_estimator"]),
        ("weather_query", "weather in Manali", "INR", ["weather"], ["flight_search", "hotel_search"]),
        ("food_query", "vegetarian restaurants in Manali", "INR", ["food"], ["flight_search", "hotel_search"]),
        ("budget_query", "estimate budget breakdown for 4 nights hotel", "INR", ["budget_estimator"], ["flight_search", "hotel_search"]),
        ("trip_planning", "Delhi to Manali 5 days", "INR", ["flight_search", "hotel_search", "maps_distance", "weather", "places", "food", "budget_estimator"], []),
        ("replan", "Update trip budget to 20000 INR", "INR", ["flight_search", "hotel_search", "maps_distance", "weather", "places", "food", "budget_estimator"], []),
    ],
)
def test_select_tools_for_intent(
    intent: str,
    message: str,
    currency: str,
    expected_tools: list,
    excluded_tools: list,
) -> None:
    selected = select_tools_for_intent(intent=intent, message=message, currency=currency)
    for t in expected_tools:
        assert t in selected
    for t in excluded_tools:
        assert t not in selected


def test_llm_extract_text_content_blocks() -> None:
    from app.core.llm import _extract_text_content

    blocks = [
        {"type": "text", "text": "Hello "},
        {"type": "text", "text": "Udaipur!", "extras": {"signature": "abc123"}},
    ]
    assert _extract_text_content(blocks) == "Hello Udaipur!"
    assert _extract_text_content("Plain text") == "Plain text"
