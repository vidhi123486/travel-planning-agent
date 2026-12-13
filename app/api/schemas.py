"""Pydantic v2 request and response schemas for the Travel Planning API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Request payload for the conversational travel planning endpoint."""

    user_id: str = Field(..., min_length=1, description="Unique identifier for the traveler.")
    session_id: Optional[str] = Field(
        default=None,
        description="Optional conversation session identifier; auto-generated if omitted.",
    )
    trip_id: Optional[str] = Field(
        default=None,
        description="Optional existing trip identifier for replanning or HITL approval.",
    )
    message: str = Field(..., min_length=1, description="Natural-language travel request or reply.")
    approve_plan: Optional[bool] = Field(
        default=None,
        description="Explicit human-in-the-loop decision when responding to an approval checkpoint.",
    )

    @field_validator("user_id", "message")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        """Ensure user_id and message are non-empty after stripping whitespace."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace-only.")
        return cleaned


class ChatResponse(BaseModel):
    """Structured travel plan, advisory, citations, and HITL state returned by /chat."""

    session_id: str
    trip_id: Optional[str] = None
    status: str
    assistant_message: str
    transport_options: List[Dict[str, Any]] = Field(default_factory=list)
    accommodation_options: List[Dict[str, Any]] = Field(default_factory=list)
    itinerary: List[Dict[str, Any]] = Field(default_factory=list)
    food_recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    budget_breakdown: Dict[str, Any] = Field(default_factory=dict)
    weather_advisory: Dict[str, Any] = Field(default_factory=dict)
    places_provider: Optional[str] = None
    travel_tips: List[str] = Field(default_factory=list)
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    reflection_summary: List[str] = Field(default_factory=list)
    tools_used: List[str] = Field(default_factory=list)
    requires_hitl: bool = False
    hitl_prompt: Optional[str] = None


class HistoryResponse(BaseModel):
    """Persisted user preferences, conversation history, and saved trips."""

    user_id: str
    preferences: Dict[str, Any] = Field(default_factory=dict)
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    trips: List[Dict[str, Any]] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Service readiness and dependency health status."""

    status: str
    app_name: str
    llm_provider: str
    database_status: str
    vector_store_status: str
    kb_chunks_count: int


class KBIngestRequest(BaseModel):
    """Request payload to ingest or refresh the travel knowledge base."""

    kb_dir: Optional[str] = Field(
        default=None,
        description="Optional custom knowledge base directory path.",
    )
    chunk_size: int = Field(
        default=500,
        description="Maximum character length of each text chunk.",
    )
    chunk_overlap: int = Field(
        default=80,
        description="Character overlap between adjacent text chunks.",
    )
    reset: bool = Field(
        default=False,
        description="Whether to reset the ChromaDB collection before re-ingesting.",
    )


class KBIngestResponse(BaseModel):
    """Summary of knowledge base ingestion into ChromaDB."""

    status: str
    documents_processed: int
    chunks_indexed: int
    collection_name: str
    persist_dir: str
    embedding_mode: str
