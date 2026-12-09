"""Unit tests for knowledge graph extraction, construction, persistence, and validation."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quizgen.graph import (  # noqa: E402
    KnowledgeGraphBuilder,
    extract_graph_from_chunks,
    validate_graph,
)
from quizgen.models import (  # noqa: E402
    ChunkGraphExtraction,
    DocumentChunk,
    Entity,
    Relationship,
)


class FakeGraphLLMClient:
    """Fake LLMClient returning deterministic entity/relationship extractions."""

    def generate_json(self, prompt: str, response_schema, system_instruction=None):
        return ChunkGraphExtraction(
            entities=[
                Entity(name="GraphRAG", entity_type="Architecture", description="Hybrid retrieval"),
                Entity(name="NetworkX", entity_type="Library", description="Graph library"),
            ],
            relationships=[
                Relationship(
                    source="GraphRAG",
                    target="NetworkX",
                    relation="USES",
                    description="GraphRAG uses NetworkX for graph traversal",
                )
            ],
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 4 for _ in texts]


def test_extract_build_save_load_graph(tmp_path: Path) -> None:
    chunks = [
        DocumentChunk(
            chunk_id="c1",
            doc_id="d1",
            filename="doc.txt",
            chunk_index=0,
            text="GraphRAG uses NetworkX.",
            char_count=23,
        )
    ]
    entities, relationships = extract_graph_from_chunks(chunks, FakeGraphLLMClient())
    assert len(entities) == 2
    assert len(relationships) == 1

    builder = KnowledgeGraphBuilder()
    builder.build(entities, relationships)
    assert builder.graph.number_of_nodes() == 2
    assert builder.graph.number_of_edges() == 1

    graph_path = tmp_path / "graph.json"
    builder.save(graph_path)
    loaded = KnowledgeGraphBuilder.load(graph_path)
    assert loaded.graph.number_of_nodes() == 2
    assert loaded.graph.has_edge("GraphRAG", "NetworkX")


def test_validate_graph_cleans_duplicates_empty_and_self_loops() -> None:
    builder = KnowledgeGraphBuilder()
    builder.add_entities(
        [
            Entity(name="Python", entity_type="Language", description="Programming language"),
            Entity(name="python", entity_type="Language"),
            Entity(name="ChromaDB", entity_type="Database"),
        ]
    )
    builder.add_relationships(
        [
            Relationship(source="Python", target="Python", relation="SELF"),
            Relationship(source="python", target="ChromaDB", relation="CONNECTS_TO"),
        ]
    )
    builder.graph.add_node("   ")

    report = validate_graph(builder.graph)
    assert report.is_valid is True
    assert report.removed_empty_nodes == 1
    assert report.merged_duplicate_nodes == 1
    assert report.removed_self_loops == 1
    assert report.node_count == 2
    assert report.edge_count == 1
    assert report.connected_components == 1
