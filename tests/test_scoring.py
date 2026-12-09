"""Unit tests for quiz scoring and feedback generation."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quizgen.models import Quiz, QuizQuestion  # noqa: E402
from quizgen.quiz import score_quiz  # noqa: E402


def test_score_quiz_calculates_score_and_feedback() -> None:
    quiz = Quiz(
        title="Sample Quiz",
        topic="GraphRAG",
        questions=[
            QuizQuestion(
                question_id="q1",
                question="What stores vectors?",
                options=["ChromaDB", "NetworkX"],
                correct_answer="ChromaDB",
                explanation="ChromaDB is the vector store.",
                source_entities=["ChromaDB"],
            ),
            QuizQuestion(
                question_id="q2",
                question="What builds the graph?",
                options=["ChromaDB", "NetworkX"],
                correct_answer="NetworkX",
                explanation="NetworkX builds the knowledge graph.",
                source_entities=["NetworkX"],
            ),
        ],
    )

    report = score_quiz(quiz, {"q1": "ChromaDB", "q2": "ChromaDB"})
    assert report.score == 1
    assert report.total == 2
    assert report.percentage == 50.0
    assert report.results[0].is_correct is True
    assert report.results[1].is_correct is False
    assert report.results[1].correct_answer == "NetworkX"
    assert "NetworkX builds" in report.results[1].explanation
