"""ChromaDB travel knowledge retriever with grounded citations and semantic user memory."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import chromadb

from app.core.config import get_settings
from app.rag.ingestion import (
    DEFAULT_KB_DIR,
    _is_ef_conflict,
    _stem_token,
    get_embedding_function,
    ingest_knowledge_base,
    normalize_destination,
)

USER_MEMORIES_COLLECTION = "user_memories"
_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "into",
    "near",
    "are",
    "was",
    "were",
    "can",
    "you",
    "trip",
    "travel",
    "plan",
    "about",
    "what",
    "best",
    "good",
}


def _tokenize_for_tiebreak(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    out: List[str] = []
    for tok in tokens:
        if len(tok) < 2 or tok in _STOPWORDS:
            continue
        out.append(_stem_token(tok))
    return out


def _compute_tiebreak_boost(
    query: str,
    content: str,
    chunk_destination: str,
    requested_destination: Optional[str],
) -> float:
    """Small bounded deterministic boost for exact query term and destination alignment."""
    q_tokens = set(_tokenize_for_tiebreak(query))
    if not q_tokens:
        return 0.0
    c_tokens = set(_tokenize_for_tiebreak(content))
    overlap_ratio = len(q_tokens & c_tokens) / float(len(q_tokens))
    boost = 0.06 * overlap_ratio

    norm_req = normalize_destination(requested_destination) if requested_destination else None
    if norm_req and norm_req != "general" and chunk_destination == norm_req:
        boost += 0.03
    elif norm_req is None:
        # Boost if chunk destination is explicitly mentioned in query
        if chunk_destination != "general" and chunk_destination.replace("-", " ") in query.lower():
            boost += 0.03

    return min(0.08, boost)


class TravelRetriever:
    """Retrieves ranked, citation-backed travel knowledge chunks from persistent ChromaDB."""

    def __init__(
        self,
        persist_dir: Optional[Union[str, Path]] = None,
        use_offline: Optional[bool] = None,
        collection_name: str = "travel_knowledge",
        kb_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir is not None else Path(settings.CHROMA_PERSIST_DIR)
        self.use_offline = use_offline
        self.collection_name = collection_name
        self.kb_dir = Path(kb_dir) if kb_dir is not None else DEFAULT_KB_DIR

    def _get_or_init_collection(self) -> Any:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.persist_dir))
        ef = get_embedding_function(use_offline=self.use_offline)

        try:
            collection = client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
        except ValueError as exc:
            if not _is_ef_conflict(exc):
                raise
            ingest_knowledge_base(
                kb_dir=self.kb_dir,
                persist_dir=self.persist_dir,
                reset=True,
                use_offline=self.use_offline,
                collection_name=self.collection_name,
            )
            client = chromadb.PersistentClient(path=str(self.persist_dir))
            collection = client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )

        if collection.count() == 0:
            ingest_knowledge_base(
                kb_dir=self.kb_dir,
                persist_dir=self.persist_dir,
                reset=False,
                use_offline=self.use_offline,
                collection_name=self.collection_name,
            )
            client = chromadb.PersistentClient(path=str(self.persist_dir))
            collection = client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )

        return collection

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        destination: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query the vector store and return ranked citations with bounded cosine similarity scores."""
        cleaned_query = (query or "").strip()
        if not cleaned_query or top_k <= 0:
            return []

        collection = self._get_or_init_collection()
        total_count = collection.count()
        if total_count == 0:
            return []

        norm_dest = normalize_destination(destination) if destination else None
        if norm_dest == "general":
            norm_dest = None
        norm_cat = category.strip().lower() if category and category.strip() else None

        filter_candidates: List[Optional[Dict[str, Any]]] = []
        if norm_dest and norm_cat:
            filter_candidates.append(
                {"$and": [{"destination": norm_dest}, {"category": norm_cat}]}
            )
            filter_candidates.append({"destination": norm_dest})
        elif norm_dest:
            filter_candidates.append({"destination": norm_dest})
        elif norm_cat:
            filter_candidates.append({"category": norm_cat})
        filter_candidates.append(None)

        n_fetch = min(max(top_k * 2, top_k), total_count)
        raw_results: Optional[Dict[str, Any]] = None

        for where_clause in filter_candidates:
            try:
                query_kwargs: Dict[str, Any] = {
                    "query_texts": [cleaned_query],
                    "n_results": n_fetch,
                    "include": ["documents", "metadatas", "distances"],
                }
                if where_clause is not None:
                    query_kwargs["where"] = where_clause
                candidate = collection.query(**query_kwargs)
                ids_list = (candidate.get("ids") or [[]])[0]
                if ids_list:
                    raw_results = candidate
                    break
            except Exception:
                continue

        if not raw_results:
            return []

        ids = (raw_results.get("ids") or [[]])[0]
        docs = (raw_results.get("documents") or [[]])[0]
        metas = (raw_results.get("metadatas") or [[]])[0]
        dists = (raw_results.get("distances") or [[]])[0]

        citations: List[Dict[str, Any]] = []
        for idx, chunk_id in enumerate(ids):
            content = str(docs[idx] if idx < len(docs) else "")
            meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
            dist = float(dists[idx] if idx < len(dists) else 1.0)
            base_score = max(0.0, min(1.0, 1.0 - dist))
            chunk_dest = str(meta.get("destination") or "general")
            boost = _compute_tiebreak_boost(
                query=cleaned_query,
                content=content,
                chunk_destination=chunk_dest,
                requested_destination=destination,
            )
            final_score = round(max(0.0, min(1.0, base_score + boost)), 4)

            citations.append(
                {
                    "chunk_id": str(chunk_id),
                    "source": str(meta.get("source") or "unknown"),
                    "destination": chunk_dest,
                    "category": str(meta.get("category") or "general"),
                    "score": final_score,
                    "content": content,
                }
            )

        citations.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        return citations[:top_k]


def retrieve_travel_knowledge(
    query: str,
    top_k: int = 5,
    destination: Optional[str] = None,
    category: Optional[str] = None,
    persist_dir: Optional[Union[str, Path]] = None,
    use_offline: Optional[bool] = None,
    collection_name: str = "travel_knowledge",
) -> List[Dict[str, Any]]:
    """Retrieve grounded travel citations from ChromaDB (auto-ingesting if empty)."""
    retriever = TravelRetriever(
        persist_dir=persist_dir,
        use_offline=use_offline,
        collection_name=collection_name,
    )
    return retriever.retrieve(
        query=query,
        top_k=top_k,
        destination=destination,
        category=category,
    )


def _get_user_memory_collection(
    persist_dir: Optional[Union[str, Path]] = None,
    use_offline: Optional[bool] = None,
) -> Tuple[Any, Path]:
    settings = get_settings()
    persist_path = Path(persist_dir) if persist_dir is not None else Path(settings.CHROMA_PERSIST_DIR)
    persist_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))
    ef = get_embedding_function(use_offline=use_offline)

    try:
        collection = client.get_or_create_collection(
            name=USER_MEMORIES_COLLECTION,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
    except ValueError as exc:
        if not _is_ef_conflict(exc):
            raise
        try:
            client.delete_collection(name=USER_MEMORIES_COLLECTION)
        except Exception:
            pass
        collection = client.create_collection(
            name=USER_MEMORIES_COLLECTION,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
    return collection, persist_path


def _sanitize_metadata(user_id: str, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    clean: Dict[str, Any] = {"user_id": user_id}
    if not metadata:
        return clean
    for key, val in metadata.items():
        if isinstance(val, (str, int, float, bool)):
            clean[str(key)] = val
        elif val is not None:
            clean[str(key)] = str(val)
    return clean


def index_user_memory(
    user_id: str,
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
    persist_dir: Optional[Union[str, Path]] = None,
    use_offline: Optional[bool] = None,
) -> str:
    """Index a semantic user memory entry into the dedicated user_memories Chroma collection."""
    cleaned_uid = (user_id or "").strip()
    cleaned_text = (text or "").strip()
    if not cleaned_uid:
        raise ValueError("user_id must not be empty")
    if not cleaned_text:
        raise ValueError("text must not be empty")

    collection, _ = _get_user_memory_collection(persist_dir=persist_dir, use_offline=use_offline)
    digest = hashlib.blake2b(f"{cleaned_uid}::{cleaned_text}".encode("utf-8"), digest_size=8).hexdigest()
    memory_id = f"{cleaned_uid}::mem_{digest}"
    meta = _sanitize_metadata(cleaned_uid, metadata)

    collection.upsert(
        ids=[memory_id],
        documents=[cleaned_text],
        metadatas=[meta],
    )
    return memory_id


def query_user_memory(
    user_id: str,
    query: str,
    top_k: int = 3,
    persist_dir: Optional[Union[str, Path]] = None,
    use_offline: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Query semantic user memories scoped strictly to user_id."""
    cleaned_uid = (user_id or "").strip()
    cleaned_query = (query or "").strip()
    if not cleaned_uid or not cleaned_query or top_k <= 0:
        return []

    collection, _ = _get_user_memory_collection(persist_dir=persist_dir, use_offline=use_offline)
    total_count = collection.count()
    if total_count == 0:
        return []

    try:
        res = collection.query(
            query_texts=[cleaned_query],
            n_results=min(top_k, total_count),
            where={"user_id": cleaned_uid},
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return []

    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    memories: List[Dict[str, Any]] = []
    for idx, mem_id in enumerate(ids):
        dist = float(dists[idx] if idx < len(dists) else 1.0)
        score = round(max(0.0, min(1.0, 1.0 - dist)), 4)
        meta = metas[idx] if idx < len(metas) and isinstance(metas[idx], dict) else {}
        memories.append(
            {
                "memory_id": str(mem_id),
                "user_id": cleaned_uid,
                "score": score,
                "content": str(docs[idx] if idx < len(docs) else ""),
                "metadata": meta,
            }
        )

    memories.sort(key=lambda item: (-item["score"], item["memory_id"]))
    return memories[:top_k]
