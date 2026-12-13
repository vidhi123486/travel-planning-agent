"""FastAPI application entrypoint and lifecycle management."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import chromadb
from fastapi import FastAPI

from app.api.routes import router
from app.core.config import get_settings
from app.db.session import close_db, init_db
from app.rag.ingestion import ingest_knowledge_base

logger = logging.getLogger(__name__)


def _is_kb_empty(persist_dir: str) -> bool:
    """Return True if the travel_knowledge Chroma collection is missing or empty."""
    path = Path(persist_dir)
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    try:
        collection = client.get_collection(
            name="travel_knowledge",
            embedding_function=None,
        )
        return int(collection.count()) == 0
    except Exception:
        return True


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize relational database and ensure ChromaDB knowledge base is populated."""
    settings = get_settings()
    logging.basicConfig(level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))

    await init_db()

    try:
        if _is_kb_empty(settings.CHROMA_PERSIST_DIR):
            ingest_knowledge_base(reset=False)
    except Exception as exc:
        logger.warning("Knowledge base startup auto-ingestion skipped/failed: %s", exc)

    try:
        yield
    finally:
        await close_db()


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application instance."""
    settings = get_settings()
    application = FastAPI(
        title=settings.APP_NAME,
        description=(
            "Modular AI-Powered Travel Planning Agent with LangGraph multi-agent "
            "orchestration, ChromaDB RAG citations, persistent user memory, and "
            "human-in-the-loop checkpoints."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()
