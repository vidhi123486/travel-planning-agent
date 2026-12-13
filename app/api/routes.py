"""REST API route handlers for /chat, /history, /health, and /kb/ingest."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import chromadb
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.graph import run_travel_agent
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    HistoryResponse,
    KBIngestRequest,
    KBIngestResponse,
)
from app.core.config import get_settings
from app.db.session import get_db_session
from app.memory.manager import MemoryManager
from app.rag.ingestion import ingest_knowledge_base

logger = logging.getLogger(__name__)

router = APIRouter()
memory_manager = MemoryManager()

_TRIP_PERSIST_STATUSES = {
    "draft",
    "replanned",
    "approved",
    "rejected",
    "awaiting_approval",
    "clarification_needed",
}


@router.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health_check(
    session: AsyncSession = Depends(get_db_session),
) -> HealthResponse:
    """Check API, database, and ChromaDB vector store readiness."""
    settings = get_settings()

    database_status = "ok"
    try:
        await session.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("Database health check failed: %s", exc)
        database_status = f"error: {exc}"

    vector_store_status = "ok"
    kb_chunks_count = 0
    try:
        persist_dir = Path(settings.CHROMA_PERSIST_DIR)
        persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(persist_dir))
        try:
            collection = client.get_collection(
                name="travel_knowledge",
                embedding_function=None,
            )
            kb_chunks_count = int(collection.count())
            if kb_chunks_count == 0:
                vector_store_status = "empty"
        except Exception:
            kb_chunks_count = 0
            vector_store_status = "empty"
    except Exception as exc:
        logger.warning("Vector store health check failed: %s", exc)
        vector_store_status = f"error: {exc}"

    overall_status = (
        "ok"
        if database_status == "ok" and not vector_store_status.startswith("error")
        else "degraded"
    )

    return HealthResponse(
        status=overall_status,
        app_name=settings.APP_NAME,
        llm_provider=settings.LLM_PROVIDER,
        database_status=database_status,
        vector_store_status=vector_store_status,
        kb_chunks_count=kb_chunks_count,
    )


@router.post("/kb/ingest", response_model=KBIngestResponse, tags=["Knowledge Base"])
async def ingest_kb(request: KBIngestRequest) -> KBIngestResponse:
    """Ingest or refresh curated travel documents into the ChromaDB vector store."""
    if request.chunk_size <= 0:
        raise HTTPException(
            status_code=400,
            detail="chunk_size must be a positive integer.",
        )
    if request.chunk_overlap < 0 or request.chunk_overlap >= request.chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be >= 0 and strictly less than chunk_size.",
        )

    if request.kb_dir is not None:
        cleaned_dir = request.kb_dir.strip()
        kb_path = Path(cleaned_dir) if cleaned_dir else None
        if kb_path is None or not kb_path.exists() or not kb_path.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Knowledge base directory not found: {request.kb_dir}",
            )

    try:
        result = ingest_knowledge_base(
            kb_dir=request.kb_dir,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            reset=request.reset,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Knowledge base ingestion failed")
        raise HTTPException(
            status_code=500,
            detail=f"Knowledge base ingestion failed: {exc}",
        ) from exc

    return KBIngestResponse(**result)


@router.post("/chat", response_model=ChatResponse, tags=["Travel Agent"])
async def chat(
    request: ChatRequest,
    session: AsyncSession = Depends(get_db_session),
) -> ChatResponse:
    """Process a travel planning, replanning, semantic search, or HITL conversation turn."""
    settings = get_settings()
    session_id = request.session_id or f"sess_{uuid.uuid4().hex[:12]}"

    existing_trip_dict: Optional[Dict[str, Any]] = None
    if request.trip_id is not None:
        existing_trip = await memory_manager.get_trip(session, request.trip_id)
        if existing_trip is None or existing_trip.user_id != request.user_id:
            raise HTTPException(
                status_code=404,
                detail=f"Trip '{request.trip_id}' not found for user '{request.user_id}'.",
            )
        existing_trip_dict = {
            "trip_id": existing_trip.trip_id,
            "user_id": existing_trip.user_id,
            "session_id": existing_trip.session_id,
            "origin": existing_trip.origin,
            "destination": existing_trip.destination,
            "days": existing_trip.days,
            "budget": existing_trip.budget,
            "currency": existing_trip.currency,
            "status": existing_trip.status,
            "itinerary": existing_trip.itinerary_json or [],
            "budget_breakdown": existing_trip.budget_breakdown_json or {},
            "reflection_notes": existing_trip.reflection_notes or [],
        }

    await memory_manager.get_or_create_user(
        session,
        request.user_id,
    )
    user_preferences = await memory_manager.get_preferences(session, request.user_id)
    recent_messages = await memory_manager.get_recent_messages(
        session, session_id, limit=10
    )

    user_msg = await memory_manager.save_message(
        session=session,
        session_id=session_id,
        user_id=request.user_id,
        role="user",
        content=request.message,
        trip_id=request.trip_id,
        metadata={
            "approve_plan": request.approve_plan,
        },
    )

    candidate_trip_id = request.trip_id or f"trip_{uuid.uuid4().hex[:12]}"
    initial_state: Dict[str, Any] = {
        "user_id": request.user_id,
        "session_id": session_id,
        "trip_id": candidate_trip_id,
        "message": request.message,
        "approve_plan": request.approve_plan,
        "user_preferences": user_preferences,
        "recent_messages": recent_messages,
        "existing_trip": existing_trip_dict,
        "replan_count": 0,
        "max_replan_iterations": settings.MAX_REPLAN_ITERATIONS,
    }

    final_state = await run_travel_agent(initial_state)

    extracted_prefs = final_state.get("extracted_preferences") or {}
    if extracted_prefs:
        await memory_manager.update_preferences(
            session, request.user_id, extracted_prefs
        )

    status = str(final_state.get("status") or "completed")
    itinerary = final_state.get("itinerary") or []
    budget_breakdown = final_state.get("budget_breakdown") or {}
    reflection_notes = final_state.get("reflection_notes") or []
    assistant_message = str(final_state.get("assistant_message") or "")

    should_save_trip = (status in _TRIP_PERSIST_STATUSES) or bool(itinerary)
    effective_trip_id: Optional[str] = request.trip_id
    if should_save_trip:
        effective_trip_id = str(final_state.get("trip_id") or candidate_trip_id)
        if user_msg.trip_id != effective_trip_id:
            user_msg.trip_id = effective_trip_id

        trip_currency = "INR"
        await memory_manager.save_trip(
            session=session,
            trip_id=effective_trip_id,
            user_id=request.user_id,
            session_id=session_id,
            origin=final_state.get("origin"),
            destination=final_state.get("destination"),
            days=final_state.get("days"),
            budget=final_state.get("budget"),
            currency=trip_currency,
            status=status,
            itinerary=itinerary,
            budget_breakdown=budget_breakdown,
            reflection_notes=reflection_notes,
        )

    await memory_manager.save_message(
        session=session,
        session_id=session_id,
        user_id=request.user_id,
        role="assistant",
        content=assistant_message,
        trip_id=effective_trip_id,
        metadata={
            "status": status,
            "intent": final_state.get("intent"),
            "tools_used": final_state.get("tools_used") or [],
            "requires_hitl": bool(final_state.get("requires_hitl", False)),
        },
    )

    raw_weather = final_state.get("weather_advisory") or {}
    clean_weather = {k: v for k, v in raw_weather.items() if k != "daily_forecast"}
    if isinstance(clean_weather.get("candidate_forecasts"), dict):
        clean_weather["candidate_forecasts"] = {
            cand: {ck: cv for ck, cv in cval.items() if ck != "daily_forecast"}
            if isinstance(cval, dict)
            else cval
            for cand, cval in clean_weather["candidate_forecasts"].items()
        }

    return ChatResponse(
        session_id=session_id,
        trip_id=effective_trip_id,
        status=status,
        assistant_message=assistant_message,
        transport_options=final_state.get("transport_options") or [],
        accommodation_options=final_state.get("accommodation_options") or [],
        itinerary=itinerary,
        food_recommendations=final_state.get("food_recommendations") or [],
        budget_breakdown=budget_breakdown,
        weather_advisory=clean_weather,
        places_provider=final_state.get("places_provider"),
        travel_tips=final_state.get("travel_tips") or [],
        citations=final_state.get("rag_citations") or [],
        reflection_summary=reflection_notes,
        tools_used=final_state.get("tools_used") or [],
        requires_hitl=bool(final_state.get("requires_hitl", False)),
        hitl_prompt=final_state.get("hitl_prompt"),
    )


@router.get("/history", response_model=HistoryResponse, tags=["Travel Agent"])
async def get_history(
    user_id: str = Query(..., min_length=1, description="User identifier."),
    session_id: Optional[str] = Query(
        default=None, description="Optional session filter."
    ),
    trip_id: Optional[str] = Query(
        default=None, description="Optional trip filter."
    ),
    limit: int = Query(
        default=50,
        ge=1,
        le=200,
        description="Maximum number of messages and trips to return.",
    ),
    session: AsyncSession = Depends(get_db_session),
) -> HistoryResponse:
    """Retrieve persisted user preferences, conversation messages, and saved trips."""
    history = await memory_manager.get_history(
        session=session,
        user_id=user_id,
        session_id=session_id,
        trip_id=trip_id,
        limit=limit,
    )
    return HistoryResponse(**history)
