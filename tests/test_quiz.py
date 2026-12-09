"""Unit tests for quiz generation and answer/explanation validation."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quizgen.models import (  # noqa: E402
    Difficulty,
    QuestionType,
    Quiz,
    QuizQuestion,
    RetrievedContext,
)
from quizgen.quiz import generate_quiz, validate_quiz  # noqa: E402


class FakeQuizLLMClient:
    """Fake LLMClient returning a deterministic Quiz."""

    def generate_json(self, prompt: str, response_schema, system_instruction=None):
        return Quiz(
            title="GraphRAG Basics",
            topic="GraphRAG",
            difficulty=Difficulty.MEDIUM,
            questions=[
                QuizQuestion(
                    question_id="q1",
                    question_type=QuestionType.MCQ,
                    difficulty=Difficulty.MEDIUM,
                    question="Which library builds the knowledge graph?",
                    options=["NetworkX", "PyPDF", "NetworkX", "Requests"],
                    correct_answer="networkx",
                    explanation="NetworkX is used to construct and traverse the knowledge graph.",
                    source_entities=["NetworkX"],
                ),
                QuizQuestion(
                    question_id="q2",
                    question_type=QuestionType.TRUE_FALSE,
                    difficulty=Difficulty.MEDIUM,
                    question="ChromaDB is used for vector storage.",
                    options=["True", "False"],
                    correct_answer="true",
                    explanation="ChromaDB stores chunk embeddings for semantic search.",
                    source_entities=["ChromaDB"],
                ),
            ],
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 4 for _ in texts]


def test_generate_and_validate_quiz() -> None:
    context = RetrievedContext(
        query="GraphRAG architecture",
        assembled_text="### Knowledge Graph Relationships\n- GraphRAG --[USES]--> NetworkX",
    )
    quiz = generate_quiz(
        context=context,
        llm_client=FakeQuizLLMClient(),
        topic="GraphRAG",
        num_questions=2,
    )
    result = validate_quiz(quiz)
    assert result.is_valid is True
    assert result.rejected_count == 0
    assert len(result.valid_questions) == 2
    assert result.valid_questions[0].options == ["NetworkX", "PyPDF", "Requests"]
    assert result.valid_questions[0].correct_answer == "NetworkX"
    assert result.valid_questions[1].correct_answer == "True"


def test_validate_quiz_rejects_invalid_questions() -> None:
    bad_quiz = Quiz(
        title="Bad Quiz",
        topic="Test",
        questions=[
            QuizQuestion(
                question_id="bad_missing_exp",
                question="What is X?",
                options=["A", "B"],
                correct_answer="A",
                explanation="",
            ),
            QuizQuestion(
                question_id="bad_answer",
                question="What is Y?",
                options=["A", "B"],
                correct_answer="Z",
                explanation="Because Z.",
            ),
            QuizQuestion(
                question_id="bad_tf",
                question="Is it true?",
                question_type=QuestionType.TRUE_FALSE,
                options=["True", "False"],
                correct_answer="Maybe",
                explanation="Not valid.",
            ),
        ],
    )
    result = validate_quiz(bad_quiz)
    assert result.is_valid is False
    assert result.rejected_count == 3
    assert len(result.issues) == 3
