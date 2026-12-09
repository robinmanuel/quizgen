"""Unit tests for ChromaDB VectorStore."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quizgen.indexing import VectorStore  # noqa: E402
from quizgen.models import DocumentChunk  # noqa: E402


class FakeEmbeddingClient:
    """Deterministic keyword-hash embedding double for unit testing."""

    def generate_json(self, prompt: str, response_schema, system_instruction=None):
        raise NotImplementedError

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        keywords = ["graph", "vector", "quiz", "python", "gemini"]
        for text in texts:
            lower = text.lower()
            vec = [float(lower.count(kw)) for kw in keywords]
            if sum(vec) == 0:
                vec = [0.1] * len(keywords)
            vectors.append(vec)
        return vectors


def test_vector_store_index_search_and_clear(tmp_path: Path) -> None:
    store = VectorStore(collection_name="test_chunks", persist_dir=tmp_path / "chroma")
    client = FakeEmbeddingClient()

    chunks = [
        DocumentChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="notes.txt",
            chunk_index=0,
            text="NetworkX builds a knowledge graph of entities.",
            char_count=46,
        ),
        DocumentChunk(
            chunk_id="c2",
            doc_id="d1",
            filename="notes.txt",
            chunk_index=1,
            text="ChromaDB stores vector embeddings for semantic search.",
            char_count=54,
        ),
        DocumentChunk(
            chunk_id="c3",
            doc_id="d1",
            filename="notes.txt",
            chunk_index=2,
            text="Gemini generates quiz questions from context.",
            char_count=45,
        ),
    ]

    indexed = store.index_chunks(chunks, client)
    assert indexed == 3
    assert store.count() == 3

    results = store.search("vector embeddings", client, top_k=2)
    assert len(results) == 2
    assert results[0].chunk_id == "c2"

    store.clear()
    assert store.count() == 0
