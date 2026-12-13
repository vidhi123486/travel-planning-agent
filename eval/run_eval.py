"""Self-contained evaluation benchmark for RAG, tool selection, budget, personalization, and latency."""

from __future__ import annotations

import asyncio
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from httpx import ASGITransport, AsyncClient

THRESHOLDS: Dict[str, Tuple[str, float]] = {
    "rag_precision_at_3": (">=", 0.60),
    "rag_recall_at_3": (">=", 0.75),
    "tool_selection_accuracy": (">=", 0.90),
    "budget_constraint_satisfaction": (">=", 0.85),
    "personalization_adherence": (">=", 0.90),
    "p95_latency_ms": ("<=", 2000.0),
}


def _compute_p95(values: List[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, int(math.ceil(0.95 * len(ordered))) - 1))
    return float(ordered[idx])


def _evaluate_rag(persist_dir: Path) -> Tuple[float, float]:
    from app.rag.retriever import retrieve_travel_knowledge

    cases: List[Tuple[str, Optional[str], Set[str]]] = [
        (
            "Delhi to Manali overnight Volvo bus fare and Kullu Bhuntar KUU flight",
            "Manali",
            {"delhi_manali_transport_and_budget.txt", "manali_kullu_guide.md"},
        ),
        (
            "peaceful mountain destinations with good trekking and fewer crowds",
            None,
            {"peaceful_mountain_treks.md", "manali_kullu_guide.md"},
        ),
        (
            "vegetarian vegan jain restaurants in Manali",
            "Manali",
            {"dietary_food_guides.json"},
        ),
        (
            "Manali monsoon weather landslide advisory and winter snow packing",
            "Manali",
            {"seasonal_weather_advisories.txt", "manali_kullu_guide.md"},
        ),
        (
            "Solang Valley Hidimba Temple Jogini Falls Old Manali",
            "Manali",
            {"manali_kullu_guide.md"},
        ),
        (
            "Jaipur Amer Fort Hawa Mahal heritage zones",
            "Jaipur",
            {"destinations_catalog.json"},
        ),
        (
            "Munnar tea ridge trek Chopta Rishikesh quiet valleys",
            None,
            {"peaceful_mountain_treks.md", "destinations_catalog.json"},
        ),
    ]

    k = 3
    precisions: List[float] = []
    recalls: List[float] = []
    for query, dest, expected_sources in cases:
        hits = retrieve_travel_knowledge(
            query=query,
            top_k=k,
            destination=dest,
            persist_dir=persist_dir,
            use_offline=True,
        )
        hit_sources = [h["source"] for h in hits]
        relevant_hits = sum(1 for s in hit_sources if s in expected_sources)
        matched_unique = len(set(hit_sources) & expected_sources)
        precisions.append(relevant_hits / float(k))
        recalls.append(matched_unique / float(len(expected_sources)))

    return sum(precisions) / len(precisions), sum(recalls) / len(recalls)


async def _evaluate_agent_workflows(client: AsyncClient) -> Dict[str, float]:
    latencies_ms: List[float] = []

    async def timed_chat(payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        resp = await client.post("/chat", json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        if resp.status_code != 200:
            raise RuntimeError(f"/chat failed ({resp.status_code}): {resp.text}")
        return resp.json()

    # 1. Tool selection accuracy cases
    tool_cases: List[Tuple[Dict[str, Any], Set[str], Set[str]]] = [
        (
            {
                "user_id": "eval_tool_1",
                "message": "Plan a 5-day trip from Delhi to Manali under 25000 INR",
            },
            {"flight_search", "hotel_search", "weather", "places", "food", "budget_estimator"},
            set(),
        ),
        (
            {
                "user_id": "eval_tool_2",
                "message": "peaceful mountain destinations with good trekking and fewer crowds",
            },
            {"places", "weather"},
            {"flight_search", "hotel_search", "budget_estimator"},
        ),
        (
            {
                "user_id": "eval_tool_3",
                "message": "What is the weather forecast in Manali in January?",
            },
            {"weather"},
            {"flight_search", "hotel_search"},
        ),
        (
            {
                "user_id": "eval_tool_4",
                "message": "Best vegetarian restaurants in Jaipur",
            },
            {"food"},
            {"flight_search", "hotel_search"},
        ),
        (
            {
                "user_id": "eval_tool_5",
                "message": "Estimate budget breakdown for 4 nights hotel and transport with 20000 INR",
            },
            {"budget_estimator"},
            {"flight_search", "hotel_search"},
        ),
        (
            {
                "user_id": "eval_tool_6",
                "message": "Plan a trip for me",
            },
            set(),
            {"flight_search", "hotel_search", "weather", "places", "food", "budget_estimator"},
        ),
    ]

    tool_passed = 0
    for payload, required_tools, forbidden_tools in tool_cases:
        out = await timed_chat(payload)
        used = set(out.get("tools_used") or [])
        if required_tools.issubset(used) and not (forbidden_tools & used):
            tool_passed += 1
    tool_accuracy = tool_passed / float(len(tool_cases))

    # 2. Budget constraint satisfaction cases
    budget_cases: List[Tuple[Dict[str, Any], int, float]] = [
        (
            {
                "user_id": "eval_b1",
                "message": "Plan a 5-day trip from Delhi to Manali under ₹25,000 with adventure and scenic places",
            },
            5,
            25000.0,
        ),
        (
            {
                "user_id": "eval_b2",
                "message": "Plan a 3-day trip from Delhi to Jaipur with budget 16000 INR",
            },
            3,
            16000.0,
        ),
        (
            {
                "user_id": "eval_b3",
                "message": "Plan a 3-day trip from Delhi to Rishikesh under 15000 INR",
            },
            3,
            15000.0,
        ),
        (
            {
                "user_id": "eval_b4",
                "message": "Plan a 4-day trip from Mumbai to Goa under 22000 INR",
            },
            4,
            22000.0,
        ),
        (
            {
                "user_id": "eval_b5",
                "message": "Plan a 4-day trip from Delhi to Manali under 18000 INR",
            },
            4,
            18000.0,
        ),
    ]

    budget_passed = 0
    for payload, expected_days, max_budget in budget_cases:
        out = await timed_chat(payload)
        bd = out.get("budget_breakdown") or {}
        total = float(bd.get("total", float("inf")))
        if (
            out.get("status") in ("draft", "replanned")
            and len(out.get("itinerary") or []) == expected_days
            and total <= max_budget
        ):
            budget_passed += 1
    budget_satisfaction = budget_passed / float(len(budget_cases))

    # 3. Personalization adherence cases (direct + cross-session memory)
    pers_checks: List[bool] = []

    p1 = await timed_chat(
        {
            "user_id": "eval_pers_1",
            "session_id": "eval_p1_s1",
            "message": (
                "Plan a 5-day trip from Delhi to Manali under 25000 INR with "
                "budget hotels and vegetarian food."
            ),
        }
    )
    p1_foods = p1.get("food_recommendations") or []
    p1_hotel = str((p1.get("budget_breakdown") or {}).get("selected_hotel", "")).lower()
    pers_checks.append(
        bool(p1_foods)
        and all("vegetarian" in [d.lower() for d in r.get("dietary_options", [])] for r in p1_foods)
        and ("budget hotel" in p1_hotel or "hostel" in p1_hotel)
    )

    # Cross-session inheritance for same user_id without restating prefs
    p2 = await timed_chat(
        {
            "user_id": "eval_pers_1",
            "session_id": "eval_p1_s2",
            "message": "Plan a 3-day trip from Delhi to Jaipur under 18000 INR",
        }
    )
    p2_foods = p2.get("food_recommendations") or []
    p2_hotel = str((p2.get("budget_breakdown") or {}).get("selected_hotel", "")).lower()
    pers_checks.append(
        bool(p2_foods)
        and all("vegetarian" in [d.lower() for d in r.get("dietary_options", [])] for r in p2_foods)
        and ("budget hotel" in p2_hotel or "hostel" in p2_hotel)
    )

    # Vegan + hostel preference
    p3 = await timed_chat(
        {
            "user_id": "eval_pers_2",
            "message": "Plan a 3-day trip from Delhi to Rishikesh under 16000 INR with hostel stay and vegan food",
        }
    )
    p3_foods = p3.get("food_recommendations") or []
    p3_hotel = str((p3.get("budget_breakdown") or {}).get("selected_hotel", "")).lower()
    pers_checks.append(
        bool(p3_foods)
        and all("vegan" in [d.lower() for d in r.get("dietary_options", [])] for r in p3_foods)
        and "hostel" in p3_hotel
    )

    # Jain preference
    p4 = await timed_chat(
        {
            "user_id": "eval_pers_3",
            "message": "Plan a 3-day trip from Delhi to Jaipur under 18000 INR with Jain food",
        }
    )
    p4_foods = p4.get("food_recommendations") or []
    pers_checks.append(
        bool(p4_foods)
        and all("jain" in [d.lower() for d in r.get("dietary_options", [])] for r in p4_foods)
    )

    personalization_adherence = sum(1 for ok in pers_checks if ok) / float(len(pers_checks))

    return {
        "tool_selection_accuracy": round(tool_accuracy, 4),
        "budget_constraint_satisfaction": round(budget_satisfaction, 4),
        "personalization_adherence": round(personalization_adherence, 4),
        "p95_latency_ms": round(_compute_p95(latencies_ms), 2),
    }


async def run_evaluation() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="travel_agent_eval_"))
    db_path = tmp_dir / "eval_travel_agent.db"
    chroma_dir = tmp_dir / "eval_chroma_db"

    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["USE_OFFLINE_EMBEDDINGS"] = "true"
    os.environ["USE_LIVE_APIS"] = "false"
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_path}"
    os.environ["CHROMA_PERSIST_DIR"] = str(chroma_dir)

    from app.core.config import get_settings

    get_settings.cache_clear()

    from app.db.session import close_db, init_db
    from app.main import app
    from app.rag.ingestion import ingest_knowledge_base

    try:
        # Setup & ingest BEFORE timing any queries
        await init_db()
        ingest_res = ingest_knowledge_base(
            persist_dir=chroma_dir,
            reset=True,
            use_offline=True,
        )

        rag_p3, rag_r3 = _evaluate_rag(chroma_dir)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://evalserver") as client:
            agent_metrics = await _evaluate_agent_workflows(client)

        metrics: Dict[str, float] = {
            "rag_precision_at_3": round(rag_p3, 4),
            "rag_recall_at_3": round(rag_r3, 4),
            **agent_metrics,
        }

        print("=== Travel Planning Agent Evaluation Report ===")
        print(
            f"Setup: documents={ingest_res['documents_processed']}, "
            f"chunks={ingest_res['chunks_indexed']}, mode={ingest_res['embedding_mode']}"
        )
        all_passed = True
        for name, (op, threshold) in THRESHOLDS.items():
            val = metrics[name]
            passed = (val >= threshold) if op == ">=" else (val <= threshold)
            if not passed:
                all_passed = False
            status_str = "PASS" if passed else "FAIL"
            print(f"  - {name}: {val} (threshold {op} {threshold}) -> {status_str}")

        overall = "PASS" if all_passed else "FAIL"
        print(f"Overall Result: {overall}")
        return 0 if all_passed else 1
    finally:
        await close_db()
        get_settings.cache_clear()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    return asyncio.run(run_evaluation())


if __name__ == "__main__":
    sys.exit(main())
