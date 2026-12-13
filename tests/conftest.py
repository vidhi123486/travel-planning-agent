"""Pytest fixtures providing isolated mock/offline DB, ChromaDB, and FastAPI test clients."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import AsyncGenerator, Generator

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

# Ensure isolated test environment before importing application modules.
_TEST_TMP_ROOT = Path(tempfile.mkdtemp(prefix="travel_agent_pytest_"))
_TEST_DB_PATH = _TEST_TMP_ROOT / "test_travel_agent.db"
_TEST_CHROMA_DIR = _TEST_TMP_ROOT / "test_chroma_db"

os.environ["LLM_PROVIDER"] = "mock"
os.environ["USE_OFFLINE_EMBEDDINGS"] = "true"
os.environ["USE_LIVE_APIS"] = "false"
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB_PATH}"
os.environ["CHROMA_PERSIST_DIR"] = str(_TEST_CHROMA_DIR)

from app.core.config import get_settings  # noqa: E402

get_settings.cache_clear()

from app.db.session import close_db, init_db  # noqa: E402
from app.main import app  # noqa: E402
from app.rag.ingestion import ingest_knowledge_base  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def isolated_test_env() -> Generator[Path, None, None]:
    """Configure isolated temp directories and mock/offline settings for the test session."""
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["USE_OFFLINE_EMBEDDINGS"] = "true"
    os.environ["USE_LIVE_APIS"] = "false"
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB_PATH}"
    os.environ["CHROMA_PERSIST_DIR"] = str(_TEST_CHROMA_DIR)
    get_settings.cache_clear()

    yield _TEST_TMP_ROOT

    get_settings.cache_clear()
    shutil.rmtree(_TEST_TMP_ROOT, ignore_errors=True)


@pytest.fixture(scope="module")
def sync_client() -> Generator[TestClient, None, None]:
    """Synchronous FastAPI TestClient running full application lifespan."""
    get_settings.cache_clear()
    with TestClient(app) as client:
        yield client


@pytest_asyncio.fixture
async def async_client(tmp_path: Path) -> AsyncGenerator[AsyncClient, None]:
    """Async httpx client backed by ASGITransport with per-test isolated SQLite DB."""
    db_file = tmp_path / "e2e_test.db"
    os.environ["LLM_PROVIDER"] = "mock"
    os.environ["USE_OFFLINE_EMBEDDINGS"] = "true"
    os.environ["USE_LIVE_APIS"] = "false"
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{db_file}"
    os.environ["CHROMA_PERSIST_DIR"] = str(_TEST_CHROMA_DIR)
    get_settings.cache_clear()

    await close_db()
    await init_db()
    ingest_knowledge_base(persist_dir=_TEST_CHROMA_DIR, reset=False, use_offline=True)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        yield client

    await close_db()
    # Restore session defaults
    os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB_PATH}"
    get_settings.cache_clear()
