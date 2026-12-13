"""RAG pipeline package for knowledge base ingestion and grounded retrieval."""

from __future__ import annotations

from app.rag.ingestion import (
    OfflineDeterministicEmbeddingFunction,
    chunk_text,
    get_embedding_function,
    ingest_knowledge_base,
    load_document,
    normalize_destination,
)
from app.rag.retriever import (
    TravelRetriever,
    index_user_memory,
    query_user_memory,
    retrieve_travel_knowledge,
)

__all__ = [
    "OfflineDeterministicEmbeddingFunction",
    "TravelRetriever",
    "chunk_text",
    "get_embedding_function",
    "index_user_memory",
    "ingest_knowledge_base",
    "load_document",
    "normalize_destination",
    "query_user_memory",
    "retrieve_travel_knowledge",
]
