"""Hybrid vector search + NetworkX graph traversal and context assembly."""

from __future__ import annotations

from collections import deque

import networkx as nx

from quizgen.gemini_client import LLMClient
from quizgen.indexing import VectorStore
from quizgen.models import DocumentChunk, RetrievedContext


class GraphRAGRetriever:
    """Combines ChromaDB vector search with NetworkX k-hop graph traversal."""

    def __init__(self, vector_store: VectorStore, graph: nx.DiGraph) -> None:
        self.vector_store = vector_store
        self.graph = graph

    def retrieve(
        self,
        query: str,
        llm_client: LLMClient,
        top_k: int = 5,
        max_hops: int = 1,
        max_graph_facts: int = 25,
    ) -> RetrievedContext:
        """Retrieve relevant chunks and graph neighborhood facts for a query."""
        chunks = self.vector_store.search(query=query, llm_client=llm_client, top_k=top_k)
        seed_entities = self._match_entities(query=query, chunks=chunks)
        graph_facts, traversed_entities = self._traverse_graph(
            seed_entities=seed_entities,
            max_hops=max_hops,
            max_facts=max_graph_facts,
        )
        assembled_text = self._assemble_context(
            query=query,
            chunks=chunks,
            graph_facts=graph_facts,
        )
        return RetrievedContext(
            query=query,
            chunks=chunks,
            graph_facts=graph_facts,
            matched_entities=traversed_entities,
            assembled_text=assembled_text,
        )

    def _match_entities(self, query: str, chunks: list[DocumentChunk]) -> list[str]:
        """Identify graph nodes mentioned in the query, retrieved chunks, or chunk provenance."""
        if self.graph.number_of_nodes() == 0:
            return []

        lower_query = query.lower()
        chunk_ids = {c.chunk_id for c in chunks}
        combined_chunk_text = " ".join(c.text.lower() for c in chunks)

        matched: list[str] = []
        for node, data in self.graph.nodes(data=True):
            node_str = str(node)
            node_lower = node_str.lower()
            node_chunks = set(data.get("source_chunk_ids", []))
            if (
                node_lower in lower_query
                or node_lower in combined_chunk_text
                or bool(chunk_ids & node_chunks)
            ):
                matched.append(node_str)
        return matched

    def _traverse_graph(
        self,
        seed_entities: list[str],
        max_hops: int = 1,
        max_facts: int = 25,
    ) -> tuple[list[str], list[str]]:
        """Perform k-hop BFS around seed entities and format directed edge facts."""
        if not seed_entities or self.graph.number_of_nodes() == 0:
            return [], []

        undirected = self.graph.to_undirected(as_view=True)
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque()

        for entity in seed_entities:
            if self.graph.has_node(entity) and entity not in visited:
                visited.add(entity)
                queue.append((entity, 0))

        while queue:
            current, depth = queue.popleft()
            if depth >= max_hops:
                continue
            for neighbor in undirected.neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

        facts: list[str] = []
        seen_edges: set[tuple[str, str]] = set()
        for u, v, data in self.graph.edges(data=True):
            if u in visited or v in visited:
                if (u, v) in seen_edges:
                    continue
                seen_edges.add((u, v))
                relation = data.get("relation", "RELATED_TO")
                desc = data.get("description", "").strip()
                fact = f"{u} --[{relation}]--> {v}"
                if desc:
                    fact += f" ({desc})"
                facts.append(fact)
                if len(facts) >= max_facts:
                    break

        return facts, sorted(visited)

    @staticmethod
    def _assemble_context(
        query: str,
        chunks: list[DocumentChunk],
        graph_facts: list[str],
    ) -> str:
        """Format retrieved chunks and graph facts into a unified prompt context."""
        sections: list[str] = [f"### Topic / Query\n{query}"]

        if graph_facts:
            facts_block = "\n".join(f"- {fact}" for fact in graph_facts)
            sections.append(f"### Knowledge Graph Relationships\n{facts_block}")

        if chunks:
            chunk_lines = []
            for idx, chunk in enumerate(chunks, start=1):
                chunk_lines.append(
                    f"[Source {idx}: {chunk.filename} | {chunk.chunk_id}]\n{chunk.text}"
                )
            sections.append("### Retrieved Document Excerpts\n" + "\n\n".join(chunk_lines))

        return "\n\n".join(sections)
