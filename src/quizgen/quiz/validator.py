"""Validation of generated quiz questions, options, answers, and explanations."""

from __future__ import annotations

from quizgen.models import QuestionType, Quiz, QuizQuestion, QuizValidationResult


def validate_quiz(quiz: Quiz) -> QuizValidationResult:
    """Validate each question's text, options, correct answer, and explanation."""
    valid_questions: list[QuizQuestion] = []
    issues: list[str] = []

    for idx, q in enumerate(quiz.questions, start=1):
        qid = q.question_id or f"q{idx}"
        if not q.question.strip():
            issues.append(f"{qid}: Empty question text.")
            continue
        if not q.explanation.strip():
            issues.append(f"{qid}: Missing explanation.")
            continue

        if q.question_type == QuestionType.TRUE_FALSE:
            norm_answer = q.correct_answer.strip().lower()
            if norm_answer not in {"true", "false"}:
                issues.append(f"{qid}: True/False answer must be 'True' or 'False'.")
                continue
            valid_questions.append(
                QuizQuestion(
                    question_id=qid,
                    question_type=q.question_type,
                    difficulty=q.difficulty,
                    question=q.question.strip(),
                    options=["True", "False"],
                    correct_answer="True" if norm_answer == "true" else "False",
                    explanation=q.explanation.strip(),
                    source_entities=q.source_entities,
                )
            )
            continue

        # MCQ validation: deduplicate options preserving order
        seen_opts: set[str] = set()
        dedup_options: list[str] = []
        for opt in q.options:
            cleaned = opt.strip()
            key = cleaned.lower()
            if cleaned and key not in seen_opts:
                seen_opts.add(key)
                dedup_options.append(cleaned)

        if len(dedup_options) < 2:
            issues.append(f"{qid}: MCQ must have at least 2 distinct options.")
            continue

        answer_clean = q.correct_answer.strip()
        matched_option = next(
            (opt for opt in dedup_options if opt.lower() == answer_clean.lower()),
            None,
        )
        if matched_option is None:
            issues.append(
                f"{qid}: Correct answer '{answer_clean}' does not match any option."
            )
            continue

        valid_questions.append(
            QuizQuestion(
                question_id=qid,
                question_type=q.question_type,
                difficulty=q.difficulty,
                question=q.question.strip(),
                options=dedup_options,
                correct_answer=matched_option,
                explanation=q.explanation.strip(),
                source_entities=q.source_entities,
            )
        )

    rejected_count = len(quiz.questions) - len(valid_questions)
    return QuizValidationResult(
        is_valid=len(valid_questions) > 0,
        valid_questions=valid_questions,
        rejected_count=rejected_count,
        issues=issues,
    )
