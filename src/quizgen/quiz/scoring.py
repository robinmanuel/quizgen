"""Quiz scoring and per-question feedback calculation."""

from __future__ import annotations

from pydantic import BaseModel, Field

from quizgen.models import Quiz


class QuestionResult(BaseModel):
    """Evaluation of a single answered quiz question."""

    question_id: str
    question: str
    user_answer: str
    correct_answer: str
    is_correct: bool
    explanation: str
    source_entities: list[str] = Field(default_factory=list)


class QuizScoreReport(BaseModel):
    """Overall score and per-question breakdown for a submitted quiz."""

    score: int
    total: int
    percentage: float
    results: list[QuestionResult] = Field(default_factory=list)


def score_quiz(quiz: Quiz, user_answers: dict[str, str]) -> QuizScoreReport:
    """Calculate quiz score and build per-question feedback."""
    results: list[QuestionResult] = []
    correct_count = 0

    for question in quiz.questions:
        selected = (user_answers.get(question.question_id) or "").strip()
        is_correct = selected.lower() == question.correct_answer.strip().lower()
        if is_correct:
            correct_count += 1
        results.append(
            QuestionResult(
                question_id=question.question_id,
                question=question.question,
                user_answer=selected or "(No answer)",
                correct_answer=question.correct_answer,
                is_correct=is_correct,
                explanation=question.explanation,
                source_entities=question.source_entities,
            )
        )

    total = len(quiz.questions)
    percentage = round((correct_count / total) * 100, 1) if total > 0 else 0.0
    return QuizScoreReport(
        score=correct_count,
        total=total,
        percentage=percentage,
        results=results,
    )
