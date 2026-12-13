"""Knowledge base loading, chunking, deterministic offline embeddings, and ChromaDB ingestion."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import chromadb
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from chromadb.utils.embedding_functions import (
    SentenceTransformerEmbeddingFunction,
    register_embedding_function,
)
from pypdf import PdfReader

from app.core.config import get_settings

SUPPORTED_EXTENSIONS = (".txt", ".md", ".pdf", ".json")
DEFAULT_KB_DIR = Path(__file__).resolve().parents[2] / "data" / "knowledge_base"

_DESTINATION_ALIASES: Dict[str, str] = {
    "manali": "manali",
    "kullu": "manali",
    "kullu-bhuntar": "manali",
    "kullu bhuntar": "manali",
    "bhuntar": "manali",
    "solang": "manali",
    "old manali": "manali",
    "leh": "leh-ladakh",
    "ladakh": "leh-ladakh",
    "leh-ladakh": "leh-ladakh",
    "leh ladakh": "leh-ladakh",
    "delhi": "delhi",
    "new delhi": "delhi",
    "jaipur": "jaipur",
    "rishikesh": "rishikesh",
    "chopta": "rishikesh",
    "goa": "goa",
    "munnar": "munnar",
    "udaipur": "udaipur",
}

_SYNONYM_CLUSTERS: Tuple[Tuple[str, ...], ...] = (
    ("peaceful", "quiet", "serene", "tranquil", "calm", "offbeat", "unexplored", "solitude"),
    ("crowd", "crowds", "crowded", "fewer", "uncrowded", "less", "minimal", "low"),
    ("trek", "treks", "trekking", "hike", "hiking", "hikes", "trail", "trails", "walk"),
    ("mountain", "mountains", "himalayan", "himalaya", "hill", "hills", "alpine", "valley", "valleys", "peak", "ridge"),
    ("veg", "vegetarian", "vegan", "plant", "jain", "satvik", "pure"),
    ("food", "restaurant", "restaurants", "cafe", "cafes", "eat", "dining", "meal", "thali", "cuisine"),
    ("bus", "volvo", "overnight", "hrtc", "himsuta", "road", "highway"),
    ("flight", "flights", "fly", "airport", "air", "kuu", "bhuntar"),
    ("budget", "cheap", "affordable", "inexpensive", "hostel", "hostels", "saving", "savings", "cost"),
    ("weather", "climate", "season", "seasonal", "temperature", "monsoon", "snow", "rain", "winter", "summer"),
    ("stay", "hotel", "hotels", "guesthouse", "homestay", "accommodation", "resort", "boutique"),
    ("temple", "temples", "monastery", "fort", "palace", "heritage", "sightseeing", "attraction", "attractions"),
)

_TOKEN_TO_SYNONYMS: Dict[str, Tuple[str, ...]] = {}
for _cluster in _SYNONYM_CLUSTERS:
    _canonical = _cluster[0]
    for _term in _cluster:
        _TOKEN_TO_SYNONYMS[_term] = (_canonical, _cluster[1] if len(_cluster) > 1 else _canonical)


def normalize_destination(destination: Optional[str]) -> str:
    """Normalize destination names and common aliases to canonical lowercase keys."""
    if not destination:
        return "general"
    cleaned = " ".join(destination.strip().lower().split())
    if not cleaned:
        return "general"
    if cleaned in _DESTINATION_ALIASES:
        return _DESTINATION_ALIASES[cleaned]
    for alias, canonical in _DESTINATION_ALIASES.items():
        if alias in cleaned:
            return canonical
    return cleaned


def _infer_destination_and_category(file_path: Path, text: str) -> Tuple[str, str]:
    """Infer destination and category metadata for unstructured .txt/.md/.pdf files."""
    stem_lower = file_path.stem.lower().replace("_", " ").replace("-", " ")

    destination = "general"
    if "peaceful" in stem_lower or "seasonal" in stem_lower or "all" in stem_lower:
        destination = "general"
    else:
        for alias, canonical in _DESTINATION_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", stem_lower):
                destination = canonical
                break

    if destination == "general" and "peaceful" not in stem_lower and "seasonal" not in stem_lower:
        text_head = text[:800].lower()
        matches = []
        for alias, canonical in _DESTINATION_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", text_head):
                matches.append(canonical)
        unique_matches = list(dict.fromkeys(matches))
        if len(unique_matches) == 1:
            destination = unique_matches[0]

    combined = f"{stem_lower} {text[:400].lower()}"
    if any(k in combined for k in ("transport", "volvo", "flight", "kullu-bhuntar", "airport")):
        category = "transport_and_budget"
    elif any(k in combined for k in ("trek", "hiking", "trail")):
        category = "trekking"
    elif any(k in combined for k in ("weather", "seasonal", "monsoon", "advisory")):
        category = "weather_advisory"
    elif any(k in combined for k in ("food", "vegetarian", "vegan", "jain", "restaurant")):
        category = "food_guide"
    elif any(k in combined for k in ("budget", "saving", "hostel")):
        category = "budget"
    elif destination != "general":
        category = "destination_guide"
    else:
        category = "general"

    return destination, category


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> List[str]:
    """Split text into overlapping chunks along natural paragraph/sentence/word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be >= 0")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be strictly less than chunk_size")

    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    n = len(cleaned)
    start = 0

    while start < n:
        hard_end = min(start + chunk_size, n)
        end = hard_end

        if hard_end < n:
            min_split = start + max(1, chunk_size // 2)
            window = cleaned[min_split:hard_end]
            split_pos = -1
            for sep, offset in (
                ("\n\n", 0),
                ("\n", 0),
                (". ", 1),
                ("! ", 1),
                ("? ", 1),
                (" ", 0),
            ):
                idx = window.rfind(sep)
                if idx != -1:
                    split_pos = min_split + idx + offset
                    break
            if split_pos > start:
                end = split_pos

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= n:
            break

        next_start = end - chunk_overlap
        if next_start <= start:
            next_start = start + 1
        while next_start < n and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def load_document(file_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load a .txt, .md, .pdf, or .json document into normalized text/metadata records."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    source = path.name
    suffix = path.suffix.lower()

    if suffix in (".txt", ".md"):
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return []
        destination, category = _infer_destination_and_category(path, text)
        return [
            {
                "text": text,
                "source": source,
                "destination": destination,
                "category": category,
            }
        ]

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages: List[str] = []
        for page in reader.pages:
            extracted = (page.extract_text() or "").strip()
            if extracted:
                pages.append(extracted)
        full_text = "\n\n".join(pages).strip()
        if not full_text:
            return []
        destination, category = _infer_destination_and_category(path, full_text)
        return [
            {
                "text": full_text,
                "source": source,
                "destination": destination,
                "category": category,
            }
        ]

    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            records = [raw]
        elif isinstance(raw, list):
            records = raw
        else:
            raise ValueError(f"JSON document must be an object or list of objects: {path}")

        loaded: List[Dict[str, Any]] = []
        for rec in records:
            if not isinstance(rec, dict):
                continue
            title = str(rec.get("title") or "").strip()
            body_raw = rec.get("content") if rec.get("content") is not None else rec.get("text")
            body = str(body_raw or "").strip()
            if not title and not body:
                continue
            if title and body and not body.lower().startswith(title.lower()):
                text = f"{title}\n{body}"
            else:
                text = body or title

            dest_raw = str(rec.get("destination") or "").strip()
            cat_raw = str(rec.get("category") or "").strip().lower()
            inferred_dest, inferred_cat = _infer_destination_and_category(path, text)
            destination = normalize_destination(dest_raw) if dest_raw else inferred_dest
            category = cat_raw or inferred_cat
            loaded.append(
                {
                    "text": text,
                    "source": source,
                    "destination": destination,
                    "category": category,
                }
            )
        return loaded

    raise ValueError(f"Unsupported document format '{suffix}' for file {path}")


def _stem_token(token: str) -> str:
    """Lightweight deterministic suffix normalization for English travel tokens."""
    if len(token) > 4:
        if token.endswith("ies"):
            return token[:-3] + "y"
        if token.endswith("ing") and len(token) > 5:
            return token[:-3]
        if token.endswith("s") and not token.endswith("ss"):
            return token[:-1]
    return token


def _hash_feature(feature: str, dim: int) -> Tuple[int, float]:
    """Map a string feature deterministically to (index, +1/-1 sign) using BLAKE2b."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    idx = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


@register_embedding_function
class OfflineDeterministicEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic L2-normalized local embedding function for offline/mock RAG operation."""

    def __init__(self, dim: int = 384) -> None:
        if int(dim) <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = (text or "").lower().strip()
        if not cleaned:
            vec[0] = 1.0
            return vec

        raw_tokens = re.findall(r"[a-z0-9]+", cleaned)
        if not raw_tokens:
            vec[0] = 1.0
            return vec

        expanded_tokens: List[str] = []
        for tok in raw_tokens:
            expanded_tokens.append(tok)
            stemmed = _stem_token(tok)
            if stemmed != tok:
                expanded_tokens.append(stemmed)
            syn = _TOKEN_TO_SYNONYMS.get(tok) or _TOKEN_TO_SYNONYMS.get(stemmed)
            if syn:
                for s in syn:
                    expanded_tokens.append(f"syn:{s}")

        token_counts = Counter(expanded_tokens)
        for token, count in token_counts.items():
            weight = 1.0 + math.log(count)
            if token.startswith("syn:"):
                weight *= 0.65
            idx, sign = _hash_feature(f"u:{token}", self.dim)
            vec[idx] += sign * weight

        for i in range(len(raw_tokens) - 1):
            bigram = f"b:{raw_tokens[i]}_{raw_tokens[i + 1]}"
            idx, sign = _hash_feature(bigram, self.dim)
            vec[idx] += sign * 0.8

        condensed = " ".join(raw_tokens)
        if len(condensed) >= 3:
            trigrams = Counter(condensed[i : i + 3] for i in range(len(condensed) - 2))
            for tg, count in trigrams.items():
                weight = 0.35 * (1.0 + math.log(count))
                idx, sign = _hash_feature(f"c:{tg}", self.dim)
                vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            vec[0] = 1.0
        else:
            vec /= norm
        return vec

    def __call__(self, input: Documents) -> Embeddings:
        texts: Iterable[str] = [input] if isinstance(input, str) else input
        return [self._embed_one(str(item)) for item in texts]

    def embed_query(self, input: Documents) -> Embeddings:
        return self.__call__(input)

    @staticmethod
    def name() -> str:
        return "offline_deterministic"

    def default_space(self) -> Space:
        return "cosine"

    def supported_spaces(self) -> List[Space]:
        return ["cosine", "l2", "ip"]

    def get_config(self) -> Dict[str, Any]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: Dict[str, Any]) -> "OfflineDeterministicEmbeddingFunction":
        return OfflineDeterministicEmbeddingFunction(dim=int(config.get("dim", 384)))


def get_embedding_function(use_offline: Optional[bool] = None) -> EmbeddingFunction[Documents]:
    """Return offline deterministic EF when requested/configured, else SentenceTransformer with fallback."""
    settings = get_settings()
    offline = settings.USE_OFFLINE_EMBEDDINGS if use_offline is None else bool(use_offline)
    if offline:
        return OfflineDeterministicEmbeddingFunction()

    try:
        return SentenceTransformerEmbeddingFunction(model_name=settings.EMBEDDING_MODEL)
    except Exception:
        return OfflineDeterministicEmbeddingFunction()


def _is_ef_conflict(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "embedding function" in msg or "conflict" in msg


def ingest_knowledge_base(
    kb_dir: Optional[Union[str, Path]] = None,
    persist_dir: Optional[Union[str, Path]] = None,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    reset: bool = False,
    use_offline: Optional[bool] = None,
    collection_name: str = "travel_knowledge",
) -> Dict[str, Any]:
    """Load, chunk, embed, and upsert all curated travel documents into persistent ChromaDB."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size")

    settings = get_settings()
    kb_path = Path(kb_dir) if kb_dir is not None else DEFAULT_KB_DIR
    if not kb_path.exists() or not kb_path.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_path}")

    persist_path = Path(persist_dir) if persist_dir is not None else Path(settings.CHROMA_PERSIST_DIR)
    persist_path.mkdir(parents=True, exist_ok=True)

    ef = get_embedding_function(use_offline=use_offline)
    embedding_mode = (
        "offline"
        if isinstance(ef, OfflineDeterministicEmbeddingFunction)
        else "sentence-transformers"
    )

    client = chromadb.PersistentClient(path=str(persist_path))
    if reset:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    try:
        collection = client.get_or_create_collection(
            name=collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
    except ValueError as exc:
        if not _is_ef_conflict(exc):
            raise
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass
        collection = client.create_collection(
            name=collection_name,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )

    files = sorted(
        p
        for p in kb_path.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    ids: List[str] = []
    documents: List[str] = []
    metadatas: List[Dict[str, Any]] = []
    documents_processed = 0

    for file_path in files:
        loaded_records = load_document(file_path)
        if not loaded_records:
            continue
        documents_processed += 1
        file_chunk_idx = 0
        for rec in loaded_records:
            chunks = chunk_text(
                rec["text"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk in chunks:
                chunk_id = f"{rec['source']}::chunk_{file_chunk_idx}"
                ids.append(chunk_id)
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": str(rec["source"]),
                        "destination": str(rec["destination"]),
                        "category": str(rec["category"]),
                        "chunk_index": file_chunk_idx,
                    }
                )
                file_chunk_idx += 1

    batch_size = 100
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return {
        "status": "ok",
        "documents_processed": documents_processed,
        "chunks_indexed": len(ids),
        "collection_name": collection_name,
        "persist_dir": str(persist_path),
        "embedding_mode": embedding_mode,
    }
