"""Unit tests for hybrid GraphRAG retrieval and context assembly."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quizgen.graph import KnowledgeGraphBuilder  # noqa: E402
from quizgen.indexing import VectorStore  # noqa: E402
from quizgen.models import DocumentChunk, Entity, Relationship  # noqa: E402
from quizgen.retrieval import GraphRAGRetriever  # noqa: E402


class FakeRetrieverClient:
    """Deterministic embedding client for testing GraphRAG retrieval."""

    def generate_json(self, prompt: str, response_schema, system_instruction=None):
        raise NotImplementedError

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        keywords = ["graphrag", "chromadb", "networkx", "gemini"]
        result = []
        for text in texts:
            lower = text.lower()
            vec = [float(lower.count(kw)) for kw in keywords]
            if sum(vec) == 0:
                vec = [0.1] * len(keywords)
            result.append(vec)
        return result


def test_graphrag_hybrid_retrieval_and_context_assembly(tmp_path: Path) -> None:
    client = FakeRetrieverClient()
    store = VectorStore(collection_name="test_graphrag", persist_dir=tmp_path / "chroma")
    chunks = [
        DocumentChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="guide.txt",
            chunk_index=0,
            text="GraphRAG retrieves semantic chunks from ChromaDB.",
            char_count=50,
        ),
        DocumentChunk(
            chunk_id="c2",
            doc_id="d1",
            filename="guide.txt",
            chunk_index=1,
            text="Unrelated cooking recipe about pasta.",
            char_count=37,
        ),
    ]
    store.index_chunks(chunks, client)

    builder = KnowledgeGraphBuilder()
    builder.build(
        entities=[
            Entity(name="GraphRAG", entity_type="System", source_chunk_ids=["c1"]),
            Entity(name="ChromaDB", entity_type="VectorDB", source_chunk_ids=["c1"]),
            Entity(name="NetworkX", entity_type="GraphLib", source_chunk_ids=["c1"]),
        ],
        relationships=[
            Relationship(source="GraphRAG", target="ChromaDB", relation="QUERIES"),
            Relationship(source="ChromaDB", target="NetworkX", relation="COMPLEMENTS"),
        ],
    )

    retriever = GraphRAGRetriever(vector_store=store, graph=builder.graph)
    ctx = retriever.retrieve(
        query="How does GraphRAG use ChromaDB?", llm_client=client, top_k=1, max_hops=2
    )

    assert len(ctx.chunks) == 1
    assert ctx.chunks[0].chunk_id == "c1"
    assert "GraphRAG" in ctx.matched_entities
    assert "NetworkX" in ctx.matched_entities
    assert any("GraphRAG --[QUERIES]--> ChromaDB" in f for f in ctx.graph_facts)
    assert any("ChromaDB --[COMPLEMENTS]--> NetworkX" in f for f in ctx.graph_facts)
    assert "### Knowledge Graph Relationships" in ctx.assembled_text
    assert "### Retrieved Document Excerpts" in ctx.assembled_text
