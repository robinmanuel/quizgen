"""Pydantic data models shared across all pipeline stages."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata extracted from an uploaded document."""

    doc_id: str
    filename: str
    file_type: str
    page_count: int = 1
    char_count: int = 0
    word_count: int = 0
    extra: dict[str, Any] = Field(default_factory=dict)


class ExtractedDocument(BaseModel):
    """Raw text and metadata extracted from a document."""

    metadata: DocumentMetadata
    text: str


class DocumentChunk(BaseModel):
    """A normalized, overlapping text chunk ready for indexing and graph extraction."""

    chunk_id: str
    doc_id: str
    filename: str
    chunk_index: int
    text: str
    char_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)


class Entity(BaseModel):
    """A knowledge graph entity extracted from document chunks."""

    name: str
    entity_type: str = "Concept"
    description: str = ""
    source_chunk_ids: list[str] = Field(default_factory=list)


class Relationship(BaseModel):
    """A directed relationship between two entities."""

    source: str
    target: str
    relation: str
    description: str = ""
    weight: float = 1.0
    source_chunk_ids: list[str] = Field(default_factory=list)


class ChunkGraphExtraction(BaseModel):
    """Structured extraction output for a single chunk."""

    entities: list[Entity] = Field(default_factory=list)
    relationships: list[Relationship] = Field(default_factory=list)


class GraphValidationReport(BaseModel):
    """Summary of graph validation and cleanup."""

    is_valid: bool
    node_count: int
    edge_count: int
    connected_components: int
    removed_self_loops: int = 0
    removed_empty_nodes: int = 0
    merged_duplicate_nodes: int = 0
    warnings: list[str] = Field(default_factory=list)


class RetrievedContext(BaseModel):
    """Combined vector + graph context assembled for quiz generation."""

    query: str
    chunks: list[DocumentChunk] = Field(default_factory=list)
    graph_facts: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    assembled_text: str = ""


class QuestionType(str, Enum):
    MCQ = "mcq"
    TRUE_FALSE = "true_false"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class QuizQuestion(BaseModel):
    """A single generated quiz question."""

    question_id: str
    question_type: QuestionType = QuestionType.MCQ
    difficulty: Difficulty = Difficulty.MEDIUM
    question: str
    options: list[str] = Field(default_factory=list)
    correct_answer: str
    explanation: str
    source_entities: list[str] = Field(default_factory=list)


class Quiz(BaseModel):
    """A complete generated quiz."""

    title: str
    topic: str
    difficulty: Difficulty = Difficulty.MEDIUM
    questions: list[QuizQuestion] = Field(default_factory=list)


class QuizValidationResult(BaseModel):
    """Validation result for a generated quiz."""

    is_valid: bool
    valid_questions: list[QuizQuestion] = Field(default_factory=list)
    rejected_count: int = 0
    issues: list[str] = Field(default_factory=list)
