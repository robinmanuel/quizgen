"""Entity and relationship extraction from document chunks using Gemini."""

from __future__ import annotations

from quizgen.gemini_client import LLMClient
from quizgen.models import ChunkGraphExtraction, DocumentChunk, Entity, Relationship

GRAPH_EXTRACTION_SYSTEM_PROMPT = (
    "You are a precise knowledge graph extractor. "
    "Extract key domain entities (concepts, people, organizations, technologies, processes, terms) "
    "and explicit directed relationships between them from the provided text. "
    "Keep entity names concise and canonical. Do not invent facts outside the text."
)


def extract_graph_from_chunk(
    chunk: DocumentChunk,
    llm_client: LLMClient,
) -> ChunkGraphExtraction:
    """Extract entities and relationships from a single DocumentChunk."""
    prompt = (
        f"Document: {chunk.filename} (Chunk {chunk.chunk_index})\n"
        f"Text:\n{chunk.text}\n\n"
        "Extract the most important entities and relationships from this text."
    )
    extraction = llm_client.generate_json(
        prompt=prompt,
        response_schema=ChunkGraphExtraction,
        system_instruction=GRAPH_EXTRACTION_SYSTEM_PROMPT,
    )
    entities = [
        Entity(
            name=e.name.strip(),
            entity_type=e.entity_type.strip() or "Concept",
            description=e.description.strip(),
            source_chunk_ids=[chunk.chunk_id],
        )
        for e in extraction.entities
        if e.name.strip()
    ]
    relationships = [
        Relationship(
            source=r.source.strip(),
            target=r.target.strip(),
            relation=r.relation.strip() or "RELATED_TO",
            description=r.description.strip(),
            weight=r.weight if r.weight > 0 else 1.0,
            source_chunk_ids=[chunk.chunk_id],
        )
        for r in extraction.relationships
        if r.source.strip() and r.target.strip()
    ]
    return ChunkGraphExtraction(entities=entities, relationships=relationships)


def extract_graph_from_chunks(
    chunks: list[DocumentChunk],
    llm_client: LLMClient,
) -> tuple[list[Entity], list[Relationship]]:
    """Extract and aggregate entities and relationships across multiple chunks."""
    all_entities: list[Entity] = []
    all_relationships: list[Relationship] = []
    for chunk in chunks:
        result = extract_graph_from_chunk(chunk, llm_client)
        all_entities.extend(result.entities)
        all_relationships.extend(result.relationships)
    return all_entities, all_relationships
