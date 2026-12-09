"""NetworkX knowledge graph construction and persistence."""

from __future__ import annotations

import json
from pathlib import Path

import networkx as nx

from quizgen.models import Entity, Relationship


class KnowledgeGraphBuilder:
    """Builds, merges, and persists a directed NetworkX knowledge graph."""

    def __init__(self, graph: nx.DiGraph | None = None) -> None:
        self.graph: nx.DiGraph = graph if graph is not None else nx.DiGraph()

    def add_entities(self, entities: list[Entity]) -> None:
        """Add or merge entities into the graph."""
        for entity in entities:
            key = entity.name.strip()
            if not key:
                continue
            if self.graph.has_node(key):
                node = self.graph.nodes[key]
                existing_chunks = set(node.get("source_chunk_ids", []))
                existing_chunks.update(entity.source_chunk_ids)
                node["source_chunk_ids"] = sorted(existing_chunks)
                if entity.description and not node.get("description"):
                    node["description"] = entity.description
                if entity.entity_type and node.get("entity_type", "Concept") == "Concept":
                    node["entity_type"] = entity.entity_type
            else:
                self.graph.add_node(
                    key,
                    entity_type=entity.entity_type or "Concept",
                    description=entity.description,
                    source_chunk_ids=sorted(set(entity.source_chunk_ids)),
                )

    def add_relationships(self, relationships: list[Relationship]) -> None:
        """Add or merge directed relationships into the graph."""
        for rel in relationships:
            src = rel.source.strip()
            tgt = rel.target.strip()
            if not src or not tgt:
                continue

            if not self.graph.has_node(src):
                self.graph.add_node(
                    src,
                    entity_type="Concept",
                    description="",
                    source_chunk_ids=sorted(set(rel.source_chunk_ids)),
                )
            if not self.graph.has_node(tgt):
                self.graph.add_node(
                    tgt,
                    entity_type="Concept",
                    description="",
                    source_chunk_ids=sorted(set(rel.source_chunk_ids)),
                )

            if self.graph.has_edge(src, tgt):
                edge = self.graph[src][tgt]
                edge["weight"] = float(edge.get("weight", 1.0)) + float(rel.weight)
                relations = set(edge.get("relations", [edge.get("relation", "RELATED_TO")]))
                relations.add(rel.relation)
                edge["relations"] = sorted(relations)
                edge["relation"] = ", ".join(edge["relations"])
                chunks = set(edge.get("source_chunk_ids", []))
                chunks.update(rel.source_chunk_ids)
                edge["source_chunk_ids"] = sorted(chunks)
            else:
                self.graph.add_edge(
                    src,
                    tgt,
                    relation=rel.relation,
                    relations=[rel.relation],
                    description=rel.description,
                    weight=float(rel.weight),
                    source_chunk_ids=sorted(set(rel.source_chunk_ids)),
                )

    def build(
        self,
        entities: list[Entity],
        relationships: list[Relationship],
    ) -> nx.DiGraph:
        """Populate the graph from entities and relationships and return it."""
        self.add_entities(entities)
        self.add_relationships(relationships)
        return self.graph

    def save(self, path: Path | str) -> None:
        """Persist the graph as node-link JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self.graph)
        target.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> KnowledgeGraphBuilder:
        """Load a persisted node-link JSON graph."""
        source = Path(path)
        if not source.exists():
            return cls()
        data = json.loads(source.read_text(encoding="utf-8"))
        graph = nx.node_link_graph(data, directed=True)
        return cls(graph=graph)
