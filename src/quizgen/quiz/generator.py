"""Context-aware quiz generation using Google Gemini."""

from __future__ import annotations

from quizgen.gemini_client import LLMClient
from quizgen.models import (
    Difficulty,
    QuestionType,
    Quiz,
    QuizQuestion,
    RetrievedContext,
)

QUIZ_GENERATION_SYSTEM_PROMPT = (
    "You are an expert educational assessment designer. "
    "Generate accurate, clear, context-aware quiz questions strictly grounded in the provided "
    "document excerpts and knowledge graph relationships. "
    "For MCQ questions, provide 4 distinct options and ensure `correct_answer` exactly matches "
    "one of the options. For True/False questions, set options to ['True', 'False'] and "
    "`correct_answer` to 'True' or 'False'. "
    "Always provide a concise explanation citing the supporting facts."
)


def generate_quiz(
    context: RetrievedContext,
    llm_client: LLMClient,
    topic: str,
    num_questions: int = 5,
    difficulty: Difficulty = Difficulty.MEDIUM,
    question_type: QuestionType = QuestionType.MCQ,
) -> Quiz:
    """Generate a Quiz from a GraphRAG RetrievedContext using Gemini."""
    if not context.assembled_text.strip():
        raise ValueError("Cannot generate a quiz from empty retrieved context.")
    if num_questions < 1 or num_questions > 20:
        raise ValueError("num_questions must be between 1 and 20.")

    prompt = (
        f"Topic: {topic}\n"
        f"Difficulty: {difficulty.value}\n"
        f"Question Type: {question_type.value}\n"
        f"Number of Questions: {num_questions}\n\n"
        f"Retrieved Context:\n{context.assembled_text}\n\n"
        f"Generate exactly {num_questions} {question_type.value} questions at "
        f"{difficulty.value} difficulty."
    )

    quiz = llm_client.generate_json(
        prompt=prompt,
        response_schema=Quiz,
        system_instruction=QUIZ_GENERATION_SYSTEM_PROMPT,
    )

    normalized_questions: list[QuizQuestion] = []
    for idx, q in enumerate(quiz.questions, start=1):
        normalized_questions.append(
            QuizQuestion(
                question_id=q.question_id.strip() or f"q{idx}",
                question_type=q.question_type,
                difficulty=q.difficulty,
                question=q.question.strip(),
                options=[opt.strip() for opt in q.options if opt.strip()],
                correct_answer=q.correct_answer.strip(),
                explanation=q.explanation.strip(),
                source_entities=[e.strip() for e in q.source_entities if e.strip()],
            )
        )

    return Quiz(
        title=quiz.title.strip() or f"Quiz: {topic}",
        topic=quiz.topic.strip() or topic,
        difficulty=difficulty,
        questions=normalized_questions,
    )
