"""Streamlit application shell and navigation for QuizGen."""

from __future__ import annotations

import streamlit as st

from quizgen.config import get_settings
from quizgen.gemini_client import GeminiClient
from quizgen.graph import KnowledgeGraphBuilder, extract_graph_from_chunks, validate_graph
from quizgen.indexing import VectorStore
from quizgen.ingestion import extract_from_bytes, preprocess_document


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
        st.info("GraphRAG retrieval, Gemini quiz generation, and interactive quiz UI will be wired in Steps 6–8.")
    elif page == "4. Results":
        st.subheader("Scoring & Explanations")
        st.info("Score calculation and grounded explanations will be wired in Step 8.")


if __name__ == "__main__":
    main()
