"""Streamlit application shell and navigation for QuizGen."""

from __future__ import annotations

import streamlit as st

from quizgen.config import get_settings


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
        st.info("Document upload, extraction, chunking, and ChromaDB indexing will be wired in Steps 3–4.")
    elif page == "2. Knowledge Graph":
        st.subheader("Knowledge Graph Explorer")
        st.info("Entity/relationship extraction, NetworkX graph construction, and validation will be wired in Step 5.")
    elif page == "3. Quiz":
        st.subheader("Quiz Generation & Interface")
        st.info("GraphRAG retrieval, Gemini quiz generation, and interactive quiz UI will be wired in Steps 6–8.")
    elif page == "4. Results":
        st.subheader("Scoring & Explanations")
        st.info("Score calculation and grounded explanations will be wired in Step 8.")


if __name__ == "__main__":
    main()
