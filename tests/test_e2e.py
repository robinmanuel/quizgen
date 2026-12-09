"""End-to-end integration test for the full GraphRAG quiz generation pipeline."""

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
from quizgen.indexing import VectorStore  # noqa: E402
from quizgen.ingestion import extract_from_bytes, preprocess_document  # noqa: E402
from quizgen.models import (  # noqa: E402
    ChunkGraphExtraction,
    Difficulty,
    Entity,
    QuestionType,
    Quiz,
    QuizQuestion,
    Relationship,
)
from quizgen.quiz import generate_quiz, score_quiz, validate_quiz  # noqa: E402
from quizgen.retrieval import GraphRAGRetriever  # noqa: E402


class FakeEndToEndLLMClient:
    """Test double supporting both graph extraction and quiz generation schemas."""

    def generate_json(self, prompt: str, response_schema, system_instruction=None):
        if response_schema is ChunkGraphExtraction:
            return ChunkGraphExtraction(
                entities=[
                    Entity(name="GraphRAG", entity_type="Architecture"),
                    Entity(name="ChromaDB", entity_type="VectorStore"),
                    Entity(name="NetworkX", entity_type="GraphEngine"),
                ],
                relationships=[
                    Relationship(source="GraphRAG", target="ChromaDB", relation="USES_VECTOR_STORE"),
                    Relationship(source="GraphRAG", target="NetworkX", relation="USES_GRAPH_ENGINE"),
                ],
            )
        if response_schema is Quiz:
            return Quiz(
                title="GraphRAG Architecture Quiz",
                topic="GraphRAG",
                difficulty=Difficulty.MEDIUM,
                questions=[
                    QuizQuestion(
                        question_id="e2e_q1",
                        question_type=QuestionType.MCQ,
                        difficulty=Difficulty.MEDIUM,
                        question="Which component does GraphRAG use as its graph engine?",
                        options=["NetworkX", "ChromaDB", "PyPDF", "Streamlit"],
                        correct_answer="NetworkX",
                        explanation="GraphRAG uses NetworkX as its knowledge graph engine.",
                        source_entities=["GraphRAG", "NetworkX"],
                    ),
                ],
            )
        raise TypeError(f"Unexpected schema: {response_schema}")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        keywords = ["graphrag", "chromadb", "networkx", "quiz"]
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [float(lower.count(kw)) for kw in keywords]
            if sum(vec) == 0:
                vec = [0.1] * len(keywords)
            vectors.append(vec)
        return vectors


def test_full_graphrag_quiz_pipeline_end_to_end(tmp_path: Path) -> None:
    client = FakeEndToEndLLMClient()
    raw_doc = (
        b"GraphRAG is an intelligent retrieval architecture. "
        b"It uses ChromaDB as a vector store and NetworkX as a graph engine "
        b"to assemble rich context for quiz generation."
    )

    # 1. Ingestion & preprocessing
    extracted = extract_from_bytes("architecture.txt", raw_doc)
    chunks = preprocess_document(extracted, chunk_size=500, chunk_overlap=50)
    assert len(chunks) >= 1

    # 2. Vector indexing
    store = VectorStore(collection_name="e2e_chunks", persist_dir=tmp_path / "chroma")
    assert store.index_chunks(chunks, client) == len(chunks)

    # 3. Knowledge graph extraction, construction & validation
    entities, relationships = extract_graph_from_chunks(chunks, client)
    builder = KnowledgeGraphBuilder()
    builder.build(entities, relationships)
    graph_report = validate_graph(builder.graph)
    assert graph_report.is_valid is True
    assert graph_report.node_count == 3
    assert graph_report.edge_count == 2

    # 4. GraphRAG retrieval
    retriever = GraphRAGRetriever(vector_store=store, graph=builder.graph)
    ctx = retriever.retrieve("GraphRAG architecture", llm_client=client, top_k=2, max_hops=1)
    assert len(ctx.chunks) >= 1
    assert len(ctx.graph_facts) == 2

    # 5. Quiz generation & validation
    raw_quiz = generate_quiz(ctx, llm_client=client, topic="GraphRAG", num_questions=1)
    validation = validate_quiz(raw_quiz)
    assert validation.is_valid is True
    assert len(validation.valid_questions) == 1

    # 6. Scoring
    final_quiz = Quiz(
        title=raw_quiz.title,
        topic=raw_quiz.topic,
        difficulty=raw_quiz.difficulty,
        questions=validation.valid_questions,
    )
    score_report = score_quiz(final_quiz, {"e2e_q1": "NetworkX"})
    assert score_report.score == 1
    assert score_report.total == 1
    assert score_report.percentage == 100.0
