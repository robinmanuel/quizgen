"""Streamlit application shell and navigation for QuizGen."""

from __future__ import annotations

import streamlit as st

from quizgen.config import get_settings
from quizgen.gemini_client import GeminiClient
from quizgen.graph import KnowledgeGraphBuilder, extract_graph_from_chunks, validate_graph
from quizgen.indexing import VectorStore
from quizgen.ingestion import extract_from_bytes, preprocess_document
from quizgen.models import Difficulty, QuestionType, Quiz
from quizgen.quiz import generate_quiz, score_quiz, validate_quiz
from quizgen.retrieval import GraphRAGRetriever


def init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults = {
        "extracted_docs": [],
        "chunks": [],
        "vector_indexed_count": 0,
        "graph_report": None,
        "current_quiz": None,
        "user_answers": {},
        "quiz_submitted": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def main() -> None:
    """Render the Streamlit application."""
    st.set_page_config(
        page_title="GraphRAG Intelligent Quiz Generator",
        page_icon="🧠",
        layout="wide",
    )
    init_session_state()

    settings = get_settings()

    with st.sidebar:
        st.title("QuizGen Settings")
        api_key = st.text_input(
            "Gemini API Key",
            value=settings.gemini_api_key,
            type="password",
            help="Loaded from GEMINI_API_KEY in .env or entered here.",
        )
        st.session_state["api_key"] = api_key
        st.caption(f"Model: `{settings.gemini_model}`")
        st.caption(f"Embeddings: `{settings.gemini_embedding_model}`")

        st.divider()
        page = st.radio(
            "Navigation",
            options=[
                "1. Upload & Index",
                "2. Knowledge Graph",
                "3. Quiz",
                "4. Results",
            ],
        )

    st.title("GraphRAG-Based Intelligent Quiz Generator")

    if page == "1. Upload & Index":
        st.subheader("Document Ingestion & Indexing")
        uploaded_files = st.file_uploader(
            "Upload PDF, DOCX, or TXT documents",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
        col1, col2 = st.columns(2)
        chunk_size = col1.number_input("Chunk size (chars)", min_value=200, max_value=3000, value=settings.default_chunk_size, step=100)
        chunk_overlap = col2.number_input("Chunk overlap (chars)", min_value=0, max_value=500, value=settings.default_chunk_overlap, step=50)

        if st.button("Extract & Preprocess Documents", disabled=not uploaded_files):
            extracted_docs = []
            all_chunks = []
            for file in uploaded_files:
                try:
                    doc = extract_from_bytes(file.name, file.getvalue())
                    chunks = preprocess_document(
                        doc,
                        chunk_size=int(chunk_size),
                        chunk_overlap=int(chunk_overlap),
                    )
                    extracted_docs.append(doc)
                    all_chunks.extend(chunks)
                except Exception as exc:
                    st.error(f"Failed to process `{file.name}`: {exc}")
            st.session_state["extracted_docs"] = extracted_docs
            st.session_state["chunks"] = all_chunks
            if extracted_docs:
                st.success(f"Extracted {len(extracted_docs)} document(s) into {len(all_chunks)} chunk(s).")

        if st.session_state["extracted_docs"]:
            st.markdown("#### Extracted Documents")
            for doc in st.session_state["extracted_docs"]:
                m = doc.metadata
                st.write(
                    f"- **{m.filename}** (`{m.file_type.upper()}`): "
                    f"{m.page_count} page(s), {m.word_count} words, {m.char_count} chars"
                )
        if st.session_state["chunks"]:
            with st.expander(f"Preview Chunks ({len(st.session_state['chunks'])})"):
                for chunk in st.session_state["chunks"][:5]:
                    st.markdown(f"**{chunk.chunk_id}** ({chunk.char_count} chars)")
                    st.text(chunk.text[:300] + ("..." if len(chunk.text) > 300 else ""))

            st.divider()
            st.markdown("#### Vector Indexing (ChromaDB)")
            vec_col1, vec_col2 = st.columns([2, 1])
            if vec_col1.button("Index Chunks into ChromaDB"):
                try:
                    runtime_settings = get_settings(st.session_state.get("api_key"))
                    client = GeminiClient(
                        api_key=runtime_settings.gemini_api_key,
                        model=runtime_settings.gemini_model,
                        embedding_model=runtime_settings.gemini_embedding_model,
                    )
                    store = VectorStore(persist_dir=runtime_settings.chroma_persist_dir)
                    indexed = store.index_chunks(st.session_state["chunks"], client)
                    st.session_state["vector_indexed_count"] = store.count()
                    st.success(f"Indexed {indexed} chunk(s). Total in ChromaDB: {store.count()}.")
                except Exception as exc:
                    st.error(f"Vector indexing failed: {exc}")

            if vec_col2.button("Clear Vector Index"):
                store = VectorStore(persist_dir=settings.chroma_persist_dir)
                store.clear()
                st.session_state["vector_indexed_count"] = 0
                st.info("ChromaDB collection cleared.")
    elif page == "2. Knowledge Graph":
        st.subheader("Knowledge Graph Explorer")
        chunks = st.session_state.get("chunks", [])
        if st.button("Extract, Build & Validate Knowledge Graph", disabled=not chunks):
            try:
                runtime_settings = get_settings(st.session_state.get("api_key"))
                client = GeminiClient(
                    api_key=runtime_settings.gemini_api_key,
                    model=runtime_settings.gemini_model,
                    embedding_model=runtime_settings.gemini_embedding_model,
                )
                entities, relationships = extract_graph_from_chunks(chunks, client)
                builder = KnowledgeGraphBuilder()
                builder.build(entities, relationships)
                report = validate_graph(builder.graph)
                builder.save(runtime_settings.graph_persist_path)
                st.session_state["graph_builder"] = builder
                st.session_state["graph_report"] = report
                st.success(
                    f"Knowledge graph built: {report.node_count} nodes, "
                    f"{report.edge_count} edges."
                )
            except Exception as exc:
                st.error(f"Knowledge graph construction failed: {exc}")

        builder = st.session_state.get("graph_builder")
        if builder is None and settings.graph_persist_path.exists():
            builder = KnowledgeGraphBuilder.load(settings.graph_persist_path)
            st.session_state["graph_builder"] = builder
            st.session_state["graph_report"] = validate_graph(builder.graph)

        report = st.session_state.get("graph_report")
        if report is not None and builder is not None:
            m1, m2, m3 = st.columns(3)
            m1.metric("Entities (Nodes)", report.node_count)
            m2.metric("Relationships (Edges)", report.edge_count)
            m3.metric("Components", report.connected_components)
            for warning in report.warnings:
                st.warning(warning)

            if builder.graph.number_of_edges() > 0:
                st.markdown("#### Relationships")
                edge_rows = [
                    {
                        "Source": u,
                        "Relation": data.get("relation", "RELATED_TO"),
                        "Target": v,
                        "Weight": data.get("weight", 1.0),
                    }
                    for u, v, data in builder.graph.edges(data=True)
                ]
                st.dataframe(edge_rows, use_container_width=True)
    elif page == "3. Quiz":
        st.subheader("Quiz Generation & Interface")
        with st.expander("Generate New Quiz", expanded=st.session_state["current_quiz"] is None):
            topic = st.text_input(
                "Topic or Focus Query",
                placeholder="e.g., Core architecture and retrieval mechanisms",
            )
            c1, c2, c3 = st.columns(3)
            num_questions = c1.number_input("Questions", min_value=1, max_value=20, value=5)
            difficulty_label = c2.selectbox("Difficulty", ["easy", "medium", "hard"], index=1)
            qtype_label = c3.selectbox("Question Type", ["mcq", "true_false"], index=0)

            r1, r2 = st.columns(2)
            top_k = r1.slider("Vector Top-K Chunks", min_value=1, max_value=10, value=settings.default_top_k)
            max_hops = r2.slider("Graph Traversal Hops", min_value=0, max_value=3, value=settings.default_graph_hops)

            if st.button("Generate Quiz via GraphRAG", disabled=not topic.strip()):
                try:
                    runtime_settings = get_settings(st.session_state.get("api_key"))
                    client = GeminiClient(
                        api_key=runtime_settings.gemini_api_key,
                        model=runtime_settings.gemini_model,
                        embedding_model=runtime_settings.gemini_embedding_model,
                    )
                    store = VectorStore(persist_dir=runtime_settings.chroma_persist_dir)
                    builder = st.session_state.get("graph_builder")
                    if builder is None:
                        builder = KnowledgeGraphBuilder.load(runtime_settings.graph_persist_path)

                    retriever = GraphRAGRetriever(vector_store=store, graph=builder.graph)
                    ctx = retriever.retrieve(
                        query=topic.strip(),
                        llm_client=client,
                        top_k=int(top_k),
                        max_hops=int(max_hops),
                    )
                    raw_quiz = generate_quiz(
                        context=ctx,
                        llm_client=client,
                        topic=topic.strip(),
                        num_questions=int(num_questions),
                        difficulty=Difficulty(difficulty_label),
                        question_type=QuestionType(qtype_label),
                    )
                    validation = validate_quiz(raw_quiz)
                    if not validation.is_valid:
                        st.error("Generated quiz failed validation: " + "; ".join(validation.issues))
                    else:
                        validated_quiz = Quiz(
                            title=raw_quiz.title,
                            topic=raw_quiz.topic,
                            difficulty=raw_quiz.difficulty,
                            questions=validation.valid_questions,
                        )
                        st.session_state["current_quiz"] = validated_quiz
                        st.session_state["retrieved_context"] = ctx
                        st.session_state["user_answers"] = {}
                        st.session_state["quiz_submitted"] = False
                        st.success(
                            f"Generated {len(validated_quiz.questions)} validated question(s)."
                        )
                        if validation.rejected_count > 0:
                            st.warning(f"Filtered out {validation.rejected_count} invalid question(s).")
                except Exception as exc:
                    st.error(f"Quiz generation failed: {exc}")

        quiz: Quiz | None = st.session_state.get("current_quiz")
        if quiz is not None:
            st.markdown(f"### {quiz.title}")
            st.caption(f"Topic: {quiz.topic} | Difficulty: {quiz.difficulty.value.title()}")

            with st.form("quiz_form"):
                answers: dict[str, str] = {}
                for idx, q in enumerate(quiz.questions, start=1):
                    st.markdown(f"**Q{idx}. {q.question}**")
                    selected = st.radio(
                        label=f"Select answer for Q{idx}",
                        options=q.options,
                        index=None,
                        key=f"ans_{q.question_id}",
                        label_visibility="collapsed",
                    )
                    if selected is not None:
                        answers[q.question_id] = selected
                    st.divider()

                submitted = st.form_submit_button("Submit Quiz")
                if submitted:
                    st.session_state["user_answers"] = answers
                    st.session_state["quiz_submitted"] = True
                    st.success("Quiz submitted! Open **4. Results** in the sidebar to view your score and explanations.")

            ctx = st.session_state.get("retrieved_context")
            if ctx is not None:
                with st.expander("Inspect Retrieved GraphRAG Context"):
                    st.text(ctx.assembled_text)

    elif page == "4. Results":
        st.subheader("Scoring & Explanations")
        quiz = st.session_state.get("current_quiz")
        if quiz is None or not st.session_state.get("quiz_submitted"):
            st.info("Generate and submit a quiz in **3. Quiz** to view your score and explanations.")
        else:
            report = score_quiz(quiz, st.session_state.get("user_answers", {}))
            m1, m2, m3 = st.columns(3)
            m1.metric("Score", f"{report.score} / {report.total}")
            m2.metric("Percentage", f"{report.percentage}%")
            m3.metric("Topic", quiz.topic)
            st.progress(report.percentage / 100.0)

            st.divider()
            for idx, res in enumerate(report.results, start=1):
                status_icon = "✅" if res.is_correct else "❌"
                with st.container(border=True):
                    st.markdown(f"**{status_icon} Q{idx}. {res.question}**")
                    st.write(f"- **Your answer:** {res.user_answer}")
                    st.write(f"- **Correct answer:** {res.correct_answer}")
                    st.info(f"**Explanation:** {res.explanation}")
                    if res.source_entities:
                        st.caption("Graph Entities: " + ", ".join(res.source_entities))


if __name__ == "__main__":
    main()
