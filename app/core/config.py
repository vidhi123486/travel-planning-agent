"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the Travel Planning Agent."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AI Travel Planning Agent"
    LOG_LEVEL: str = "INFO"

    # LLM configuration
    LLM_PROVIDER: str = "gemini"  # gemini | openai | mock
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    OPENAI_API_KEY: str = ""
    OPENAI_MODEL: str = "gpt-4o-mini"

    # Database configuration
    DATABASE_URL: str = "sqlite+aiosqlite:///./data/travel_agent.db"

    # Vector store & embeddings
    CHROMA_PERSIST_DIR: str = "./data/chroma_db"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    USE_OFFLINE_EMBEDDINGS: bool = False

    # External travel APIs (Open-Meteo & OpenTripMap)
    USE_LIVE_APIS: bool = True
    OPENMETEO_API_KEY: str = ""
    OPENMETEO_TIMEOUT_SECONDS: float = 8.0
    OPENTRIPMAP_API_KEY: str = ""
    OPENTRIPMAP_TIMEOUT_SECONDS: float = 8.0

    # Agentic orchestration settings
    HITL_BUDGET_THRESHOLD_MULTIPLIER: float = 1.15
    MAX_REPLAN_ITERATIONS: int = 2


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
