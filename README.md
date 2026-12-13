# AI-Powered Travel Planning Agent

A modular, production-structured **AI-Powered Travel Planning Agent** exposed through a RESTful **FastAPI** interface (`POST /chat`, `GET /history`, `GET /health`, `POST /kb/ingest`). It combines **LangGraph** multi-agent orchestration with **Gemini API**, **ChromaDB** Retrieval-Augmented Generation (RAG) with grounded citations, **7 independent travel tools** (including live **Open-Meteo** weather and **OpenTripMap** attractions with offline fallback, strictly budgeted in **INR**), **self-reflection & replanning**, **Human-in-the-Loop (HITL)** checkpoints, and persistent relational user/trip memory via **PostgreSQL** (with automatic **SQLite** fallback for local development and testing).

---

## Architecture Overview

```mermaid
flowchart TD
    Client["REST Client / Swagger UI (/docs)"] --> API["FastAPI Interface (/chat, /history, /health, /kb/ingest)"]
    API --> Memory["SQLAlchemy Async Memory Manager (PostgreSQL / SQLite)"]
    API --> Graph["LangGraph Multi-Agent Orchestrator"]

    subgraph Agents["Multi-Agent Collaboration"]
        Sup["1. Supervisor / Router Node"]
        Res["2. Travel Research Node (RAG)"]
        TS["3. Transport & Stay Node"]
        Exp["4. Experiences & Advisory Node"]
        Opt["5. Budget & Itinerary Optimizer Node"]
        Ref["6. Self-Reflection & HITL Reviewer Node"]

        Sup -- "clarification / HITL decision" --> API
        Sup --> Res
        Res -- "transport / stay needed" --> TS --> Exp
        Res -- "experiences only" --> Exp
        Res -- "budget query only" --> Opt
        Exp --> Opt --> Ref
        Ref -- "Constraint Failed (Replan <= MAX_REPLAN_ITERATIONS)" --> Opt
        Ref -- "HITL Approval / Final Plan" --> API
    end

    Graph --> Agents
    Agents --> LLM["Gemini API (LLM Reasoning & Summaries)"]
    Memory --> DB["PostgreSQL / SQLite (Users, Preferences, Trips, Messages)"]
    Res --> RAG["RAG Pipeline (SentenceTransformers + ChromaDB)"]
    TS & Exp & Opt --> Tools["7 Travel Tools (Open-Meteo, OpenTripMap + Mocked Providers)"]
    Tools --> Ext["External APIs (Open-Meteo Weather, OpenTripMap Places)"]
```

---

## Multi-Agent Workflow (`LangGraph`)

The orchestrator (`app/agents/state.py`, `app/agents/nodes.py`, `app/agents/graph.py`) coordinates six specialized nodes over a shared `TravelAgentState`:

1. **`supervisor_node` (Planner & Router)**
   - Parses user intent (`trip_planning`, `replan`, `semantic_search`, `budget_query`, `weather_query`, `food_query`, `hitl_approval`, `hitl_rejected`, `clarification_needed`) using LLM JSON extraction when configured (`gemini` / `openai`) with deterministic regex/keyword extraction fallback (`LLM_PROVIDER=mock`).
   - Merges long-term user preferences (`dietary_restrictions`, `accommodation_types`, `travel_styles`) across sessions while **never** auto-filling a missing destination from `preferred_destinations`.
   - Carries forward partial slots across clarification turns and selects only relevant tools via `select_tools_for_intent`.

2. **`research_node` (Travel Research Agent — RAG)**
   - Queries ChromaDB (`retrieve_travel_knowledge`) for destination insights, trekking trails, food guides, transport advisories, and seasonal tips, returning ranked `rag_citations` and `travel_tips`.
   - Optionally recalls historical feedback from the `user_memories` Chroma collection.

3. **`transport_stay_node` (Transport & Accommodation Agent)**
   - Invokes `search_transport`, `search_hotels`, and `calculate_distance` when selected for the intent, computing round-trip transport pricing in INR and matching hotel options.

4. **`experiences_node` (Local Experiences & Weather Agent)**
   - Invokes `get_weather_forecast`, `search_places` (with `exclude_crowded=True` for peaceful/low-crowd queries), and `recommend_food` (filtered by dietary restrictions such as vegetarian, vegan, or Jain).

5. **`optimizer_node` (Budget & Itinerary Optimizer)**
   - Performs cost arithmetic and budget breakdown strictly in **INR**.
   - Clusters attractions by geographical `zone` and `best_slot` (`morning`, `afternoon`, `evening`) to minimize backtracking across days.
   - On replan iterations (`replan_count > 0`), shifts toward lower-cost transport (e.g., overnight Volvo bus instead of flight) and budget accommodation tiers.

6. **`reflection_node` (Self-Reflection Loop & HITL Reviewer)**
   - Verifies budget (`total <= budget`), day coverage (`len(itinerary) == days`), dietary/accommodation adherence, and route logic.
   - **Self-Reflection Loop**: If the plan exceeds budget and `replan_count < MAX_REPLAN_ITERATIONS` (default `2`), routes back to `optimizer_node` with tighter cost constraints.
   - **HITL Checkpoints**:
     - **Clarification Checkpoint (`status="clarification_needed"`)**: Pauses when critical trip details (such as `destination` or `days`) are missing and prompts the user.
     - **Over-Budget Approval Checkpoint (`status="awaiting_approval"`)**: Pauses when the optimized cost still exceeds the budget after max replan iterations (highlighting comparisons against `HITL_BUDGET_THRESHOLD_MULTIPLIER`), letting the user approve (`approve_plan=true`), reject (`approve_plan=false`), or revise constraints via `POST /chat` with `trip_id`.

---

## 7 Independent Travel Tools & External/Mocked API Disclosure

> **Live & Mocked API Disclosure**:
> - **Weather (`app/tools/weather.py`)**: Uses live **Open-Meteo** geocoding + forecast API (`USE_LIVE_APIS=true`, optional `OPENMETEO_API_KEY`) with automatic fallback to seasonal profiles when offline or out of forecast range.
> - **Places & Attractions (`app/tools/places.py`)**: Uses live **OpenTripMap** places API when `OPENTRIPMAP_API_KEY` and `USE_LIVE_APIS=true` are configured, with automatic fallback to the local catalog.
> - **Transport, Hotels, Food, Maps Distance & Budget (`INR` only)**: Deterministic mocked service providers (`"mocked": True`) covering `Delhi`, `Manali`, `Kullu-Bhuntar`, `Jaipur`, `Rishikesh`, `Goa`, `Leh-Ladakh`, `Munnar`, and `Udaipur`.

| # | Module | Function | Responsibility |
|---|---|---|---|
| 1 | `app/tools/flight_search.py` | `search_transport` (`search_flights`) | Searches flights, trains, and overnight Volvo/HRTC buses in `INR`. |
| 2 | `app/tools/hotel_search.py` | `search_hotels` | Filters stays by city, nights, nightly `INR` budget, rating, and type (`hostel`, `budget hotel`, `boutique`, `resort`). |
| 3 | `app/tools/weather.py` | `get_weather_forecast` | Live **Open-Meteo** daily forecast, precipitation risk, travel advisories, and packing tips (with seasonal fallback). |
| 4 | `app/tools/places.py` | `search_places` | Live **OpenTripMap** attractions/POIs (with local catalog fallback), zones, `best_slot`, and `crowd_level` filtering. |
| 5 | `app/tools/food.py` | `recommend_food` | Recommends local restaurants filtered by dietary restrictions (`vegetarian`, `vegan`, `jain`, `gluten-free`), cuisine, and cost tier. |
| 6 | `app/tools/maps_distance.py` | `calculate_distance` | Computes inter-city and intra-city zone distances and travel durations with Haversine fallback. |
| 7 | `app/tools/budget_estimator.py` | `estimate_budget` | Calculates itemized `INR` trip cost (`transport`, `accommodation`, `food`, `activities`, `buffer`), budget delta, and optimization suggestions. |

**Dynamic Tool Selection (`select_tools_for_intent` in `app/tools/__init__.py`)**:
- `trip_planning` / `replan`: runs transport, stay, distance, weather, places, food, and budget tools.
- `semantic_search`: runs `places` + `weather` only (skips flight, hotel, and budget tools).
- `budget_query`: runs `budget_estimator` (`INR` only).
- `weather_query` / `food_query`: runs only `weather` or `food`.
- `clarification_needed` / `hitl_approval` / `hitl_rejected`: skips all tools (`[]`).

---

## RAG Knowledge Base Pipeline

Implemented in `app/rag/ingestion.py` and `app/rag/retriever.py` with curated documents in `data/knowledge_base/`:

- **Supported Formats**: `.txt`, `.md`, `.pdf` (via `pypdf`), and structured `.json`.
- **Chunking**: Configurable `chunk_text(text, chunk_size=500, chunk_overlap=80)` splitting on paragraph, sentence, and whitespace boundaries with sliding overlap.
- **Embeddings & Offline Fallback**:
  - Uses `sentence-transformers/all-MiniLM-L6-v2` by default when `USE_OFFLINE_EMBEDDINGS=false` and the model is available.
  - Automatically falls back to `OfflineDeterministicEmbeddingFunction` (384-dim L2-normalized unigram/bigram/character-trigram hashing with travel synonym expansion) whenever `USE_OFFLINE_EMBEDDINGS=true` or HuggingFace model loading fails offline.
- **Persistent Vector Store & Citations**:
  - Stored in ChromaDB (`CHROMA_PERSIST_DIR`, collection `"travel_knowledge"`, cosine space) with deterministic chunk IDs (`{source}::chunk_{idx}`) for idempotent upserts.
  - Auto-ingests on FastAPI startup if the collection is missing or empty.
  - Returns grounded citations containing `chunk_id`, `source`, `destination`, `category`, `score` (`[0.0, 1.0]`), and `content`.

---

## Database & Vector DB Configuration

Configuration is managed via `app/core/config.py` (`Settings`) and `.env`:

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai`, or `mock` (deterministic offline mode) |
| `GEMINI_API_KEY` / `GEMINI_MODEL` | `""` / `gemini-3.5-flash-lite` | Google Gemini credentials and model |
| `OPENAI_API_KEY` / `OPENAI_MODEL` | `""` / `gpt-4o-mini` | OpenAI credentials and model |
| `USE_LIVE_APIS` | `true` | Enable live Open-Meteo & OpenTripMap calls (falls back to mock if offline/unavailable) |
| `OPENMETEO_API_KEY` | `""` | Optional commercial Open-Meteo API key (leave empty for free tier) |
| `OPENTRIPMAP_API_KEY` | `""` | OpenTripMap API key for live attractions/places search |
| `DATABASE_URL` | `sqlite+aiosqlite:///./data/travel_agent.db` | SQLAlchemy async URL; set to `postgresql+asyncpg://travel_user:travel_pass@localhost:5432/travel_db` for PostgreSQL |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | Persistent ChromaDB directory |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | SentenceTransformer model name |
| `USE_OFFLINE_EMBEDDINGS` | `false` | Set `true` for zero-network deterministic embeddings |
| `HITL_BUDGET_THRESHOLD_MULTIPLIER` | `1.15` | Multiplier used in HITL budget overrun advisories |
| `MAX_REPLAN_ITERATIONS` | `2` | Maximum automatic self-reflection replan loops |

- **Relational Persistence (`app/db/models.py`, `app/memory/manager.py`)**:
  - **PostgreSQL** (`asyncpg`) is preconfigured in `docker-compose.yml` for containerized/production deployments.
  - **SQLite** (`aiosqlite`) is the default zero-dependency fallback for local development and automated testing.
  - Persists `users`, `user_preferences`, `trips`, and `conversation_messages`.

---

## Installation & Running

### 1. Local Setup (`.venv`)

```bash
# Create & activate virtual environment
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows (cmd): .venv\Scripts\activate.bat

# Install project and dev dependencies
pip install -e ".[dev]"

# Copy environment template and configure keys (or set LLM_PROVIDER=mock for offline use)
cp .env.example .env
```

Start the FastAPI server:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive Swagger / OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### 2. Docker Setup (FastAPI + PostgreSQL)

```bash
docker compose up -d --build
```

This starts `postgres:16-alpine` (port `5432`) with health checks and builds/runs the FastAPI service (`port 8000`) connected via `postgresql+asyncpg://...` and persistent Docker volumes (`postgres_data`, `chroma_data`).

### 3. Tests & Evaluation

```bash
# Run unit, RAG, and end-to-end API tests
python -m pytest -v

# Run evaluation benchmark (RAG Precision@3/Recall@3, tool accuracy, budget satisfaction, personalization, latency)
python -m eval.run_eval
```

---

## API Usage Examples (`curl`)

### Health Check (`GET /health`)

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool
```

### Knowledge Base Ingestion (`POST /kb/ingest`)

```bash
curl -s -X POST http://127.0.0.1:8000/kb/ingest \
  -H "Content-Type: application/json" \
  -d '{
    "chunk_size": 500,
    "chunk_overlap": 80,
    "reset": false
  }' | python3 -m json.tool
```

### Plan a Trip (`POST /chat`)

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "traveler_1",
    "message": "Plan a 5-day trip from Delhi to Manali under 25000 INR. I prefer budget hotels, vegetarian food, adventure and scenic places."
  }' | python3 -m json.tool
```

Example response (abbreviated):

```json
{
  "session_id": "sess_957f83ec786d",
  "trip_id": "trip_1a135e369570",
  "status": "draft",
  "assistant_message": "Experience a 5-day verified trip from Delhi to Manali...",
  "budget_breakdown": {
    "currency": "INR",
    "total": 14341.8,
    "target_budget": 25000.0,
    "within_budget": true
  },
  "weather_advisory": {
    "provider": "open-meteo",
    "condition": "Snowfall / snow showers",
    "temp_min_c": -10.4,
    "temp_max_c": 11.7
  },
  "places_provider": "opentripmap",
  "tools_used": ["flight_search", "hotel_search", "maps_distance", "weather", "places", "food", "budget_estimator"],
  "requires_hitl": false
}
```

### Mid-Session Replanning or HITL Approval (`POST /chat` with `trip_id`)

```bash
# Approve an awaiting_approval plan
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "traveler_1",
    "session_id": "<session_id_from_previous_response>",
    "trip_id": "<trip_id_from_previous_response>",
    "message": "Yes, approve this plan.",
    "approve_plan": true
  }' | python3 -m json.tool
```

### Semantic Destination Search (`POST /chat`)

```bash
curl -s -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "traveler_1",
    "message": "Suggest peaceful mountain destinations with good trekking and fewer crowds"
  }' | python3 -m json.tool
```

### Retrieve User Preferences, Conversation Logs & Trips (`GET /history`)

```bash
curl -s "http://127.0.0.1:8000/history?user_id=traveler_1&limit=50" | python3 -m json.tool
```
