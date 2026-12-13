"""Unit and retrieval quality tests for the RAG ingestion and ChromaDB retriever."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import chromadb
import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from pypdf import PdfReader

from app.rag.ingestion import (
    DEFAULT_KB_DIR,
    OfflineDeterministicEmbeddingFunction,
    chunk_text,
    ingest_knowledge_base,
    load_document,
)
from app.rag.retriever import (
    TravelRetriever,
    index_user_memory,
    query_user_memory,
    retrieve_travel_knowledge,
)


def _create_minimal_pdf(pdf_path: Path, text: str) -> None:
    """Write a minimal single-page PDF with an uncompressed text stream readable by pypdf."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects: List[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n"
        ),
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        (
            f"5 0 obj\n<< /Length {len(stream_data)} >>\nstream\n".encode("latin-1")
            + stream_data
            + b"\nendstream\nendobj\n"
        ),
    ]

    header = b"%PDF-1.4\n"
    offsets: List[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_offset = len(body)
    xref = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")]
    for off in offsets:
        xref.append(f"{off:010d} 00000 n \n".encode("latin-1"))

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("latin-1")
    pdf_path.write_bytes(bytes(body) + b"".join(xref) + trailer)


@register_embedding_function
class _DummyConflictEF(EmbeddingFunction[Documents]):
    """Alternative EF used solely to test EF-conflict recovery."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        texts = [input] if isinstance(input, str) else list(input)
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]

    @staticmethod
    def name() -> str:
        return "dummy_conflict_test_ef"

    def get_config(self) -> Dict[str, int]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: Dict[str, int]) -> "_DummyConflictEF":
        return _DummyConflictEF(dim=int(config.get("dim", 8)))


class TestChunking:
    def test_chunk_text_empty_and_short(self) -> None:
        assert chunk_text("") == []
        assert chunk_text("   \n\t  ") == []
        assert chunk_text("Short Manali tip.", chunk_size=100, chunk_overlap=20) == [
            "Short Manali tip."
        ]

    def test_chunk_text_validation_errors(self) -> None:
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=0, chunk_overlap=0)
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=100, chunk_overlap=-1)
        with pytest.raises(ValueError):
            chunk_text("abc", chunk_size=100, chunk_overlap=100)

    def test_chunk_text_sliding_overlap(self) -> None:
        sentence = "Manali offers Solang Valley, Hidimba Temple, and peaceful mountain treks. "
        text = sentence * 12
        chunks = chunk_text(text, chunk_size=180, chunk_overlap=40)
        assert len(chunks) >= 4
        assert all(0 < len(c) <= 180 for c in chunks)
        # Adjacent chunks should share trailing/leading word overlap
        tail_words = set(chunks[0].split()[-4:])
        head_words = set(chunks[1].split()[:8])
        assert tail_words & head_words


class TestDocumentLoading:
    def test_load_txt_md_json_and_pdf(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "manali_tips.txt"
        txt_file.write_text("Overnight Volvo buses run from Delhi to Manali.", encoding="utf-8")
        txt_records = load_document(txt_file)
        assert len(txt_records) == 1
        assert txt_records[0]["destination"] == "manali"
        assert txt_records[0]["category"] == "transport_and_budget"

        md_file = tmp_path / "peaceful_treks.md"
        md_file.write_text("# Peaceful Mountain Treks\nMunnar and Tirthan offer quiet trails.", encoding="utf-8")
        md_records = load_document(md_file)
        assert len(md_records) == 1
        assert md_records[0]["category"] == "trekking"

        json_file = tmp_path / "custom.json"
        json_file.write_text(
            json.dumps(
                [
                    {
                        "title": "Jaipur Vegetarian Guide",
                        "destination": "Jaipur",
                        "category": "food_guide",
                        "content": "Try Dal Baati Churma at LMB.",
                    }
                ]
            ),
            encoding="utf-8",
        )
        json_records = load_document(json_file)
        assert len(json_records) == 1
        assert json_records[0]["destination"] == "jaipur"
        assert json_records[0]["category"] == "food_guide"

        pdf_file = tmp_path / "manali_advisory.pdf"
        _create_minimal_pdf(pdf_file, "Manali Solang Valley trekking and Hidimba Temple guide")
        reader = PdfReader(str(pdf_file))
        assert "Manali" in (reader.pages[0].extract_text() or "")

        pdf_records = load_document(pdf_file)
        assert len(pdf_records) == 1
        assert "Manali" in pdf_records[0]["text"]
        assert pdf_records[0]["source"] == "manali_advisory.pdf"
        assert pdf_records[0]["destination"] == "manali"

    def test_load_document_errors(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_document(tmp_path / "does_not_exist.txt")
        bad_ext = tmp_path / "image.png"
        bad_ext.write_bytes(b"png")
        with pytest.raises(ValueError):
            load_document(bad_ext)


class TestIngestionAndRetrieval:
    def test_ingestion_idempotency_and_citations(self, tmp_path: Path) -> None:
        persist_dir = tmp_path / "chroma_idempotent"
        first = ingest_knowledge_base(
            kb_dir=DEFAULT_KB_DIR,
            persist_dir=persist_dir,
            reset=True,
            use_offline=True,
        )
        second = ingest_knowledge_base(
            kb_dir=DEFAULT_KB_DIR,
            persist_dir=persist_dir,
            reset=False,
            use_offline=True,
        )
        assert first["status"] == "ok"
        assert first["embedding_mode"] == "offline"
        assert first["documents_processed"] >= 6
        assert first["chunks_indexed"] > 10
        assert second["chunks_indexed"] == first["chunks_indexed"]

        client = chromadb.PersistentClient(path=str(persist_dir))
        col = client.get_collection(
            name="travel_knowledge",
            embedding_function=OfflineDeterministicEmbeddingFunction(),
        )
        assert col.count() == first["chunks_indexed"]

        citations = retrieve_travel_knowledge(
            query="Delhi to Manali overnight Volvo bus and budget tips",
            top_k=4,
            destination="Manali",
            persist_dir=persist_dir,
            use_offline=True,
        )
        assert len(citations) >= 1
        required_keys = {"chunk_id", "source", "destination", "category", "score", "content"}
        for cit in citations:
            assert required_keys.issubset(cit.keys())
            assert 0.0 <= cit["score"] <= 1.0
            assert cit["content"]
        assert citations == sorted(citations, key=lambda c: (-c["score"], c["chunk_id"]))

    def test_ef_conflict_reload_resilience(self, tmp_path: Path) -> None:
        persist_dir = tmp_path / "chroma_conflict"
        client = chromadb.PersistentClient(path=str(persist_dir))
        client.create_collection(
            name="travel_knowledge",
            embedding_function=_DummyConflictEF(),
            metadata={"hnsw:space": "cosine"},
        )

        # Retriever should detect EF conflict, reset/re-ingest cleanly, and return results
        retriever = TravelRetriever(
            persist_dir=persist_dir,
            use_offline=True,
            kb_dir=DEFAULT_KB_DIR,
        )
        results = retriever.retrieve("peaceful mountain trekking fewer crowds", top_k=3)
        assert len(results) == 3
        assert all(0.0 <= r["score"] <= 1.0 for r in results)

    def test_user_memory_isolation(self, tmp_path: Path) -> None:
        persist_dir = tmp_path / "chroma_mem"
        mem_id = index_user_memory(
            user_id="user_alpha",
            text="Prefers vegetarian thalis and quiet mountain hostels",
            metadata={"type": "preference"},
            persist_dir=persist_dir,
            use_offline=True,
        )
        assert mem_id.startswith("user_alpha::mem_")
        alpha_hits = query_user_memory(
            user_id="user_alpha",
            query="vegetarian mountain stay",
            top_k=3,
            persist_dir=persist_dir,
            use_offline=True,
        )
        beta_hits = query_user_memory(
            user_id="user_beta",
            query="vegetarian mountain stay",
            top_k=3,
            persist_dir=persist_dir,
            use_offline=True,
        )
        assert len(alpha_hits) == 1
        assert beta_hits == []

    def test_retrieval_precision_and_recall_at_3(self, tmp_path: Path) -> None:
        persist_dir = tmp_path / "chroma_metrics"
        ingest_knowledge_base(
            kb_dir=DEFAULT_KB_DIR,
            persist_dir=persist_dir,
            reset=True,
            use_offline=True,
        )

        # (query, destination_filter, expected_relevant_sources)
        benchmark: List[Tuple[str, Optional[str], Set[str]]] = [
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
        ]

        k = 3
        precisions: List[float] = []
        recalls: List[float] = []
        for query, dest, relevant_sources in benchmark:
            hits = retrieve_travel_knowledge(
                query=query,
                top_k=k,
                destination=dest,
                persist_dir=persist_dir,
                use_offline=True,
            )
            hit_sources = [h["source"] for h in hits]
            rel_hits = sum(1 for src in hit_sources if src in relevant_sources)
            matched_relevant = len(set(hit_sources) & relevant_sources)
            precisions.append(rel_hits / float(k))
            recalls.append(matched_relevant / float(len(relevant_sources)))

        avg_precision = sum(precisions) / len(precisions)
        avg_recall = sum(recalls) / len(recalls)
        assert avg_precision >= 0.60, f"Precision@3 too low: {avg_precision:.3f}"
        assert avg_recall >= 0.75, f"Recall@3 too low: {avg_recall:.3f}"
