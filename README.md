# GraphRAG-Based Intelligent Quiz Generator

Generate context-aware quizzes from uploaded documents (**PDF**, **DOCX**, **TXT**) using hybrid **Knowledge Graph (NetworkX)** + **Vector (ChromaDB)** retrieval powered by **Google Gemini** and **Streamlit**.

## Features

- **Document Ingestion & Preprocessing:** Upload PDF, DOCX, and TXT files, extract text and metadata, normalize text, and split into overlapping chunks.
- **Vector Indexing:** Generate Gemini embeddings and store/query chunks in ChromaDB.
- **Knowledge Graph:** Extract entities and directed relationships via Gemini, construct and persist a NetworkX `DiGraph`, and validate/deduplicate nodes and edges.
- **Hybrid GraphRAG Retrieval:** Combine semantic vector search with k-hop graph neighborhood traversal to assemble unified context.
- **Quiz Generation & Validation:** Generate MCQ and True/False quizzes at configurable difficulty levels, validating options, answers, and explanations.
- **Interactive Quiz & Scoring UI:** Take quizzes in Streamlit, submit answers, and review scores with grounded explanations and source graph entities.

## Project Structure

```text
app.py                          # Streamlit root entrypoint
requirements.txt                # Python dependencies
.env.example                    # Environment variable template
src/quizgen/
├── config.py                   # Settings & environment loading
├── models.py                   # Pydantic schemas
├── gemini_client.py            # Google Gemini wrapper (JSON + embeddings)
├── ingestion/                  # PDF/DOCX/TXT extraction & chunking
├── indexing/                   # ChromaDB vector store
├── graph/                      # Entity/relation extraction, NetworkX builder & validator
├── retrieval/                  # Hybrid GraphRAG retriever
├── quiz/                       # Quiz generator, validator & scorer
└── ui/app.py                   # Streamlit application
tests/                          # Unit and end-to-end tests
```

## Quick Start

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash
   GEMINI_EMBEDDING_MODEL=gemini-embedding-001
   ```
   *(You can also enter the API key directly in the Streamlit sidebar.)*

3. **Run the Streamlit app:**
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```

4. **Run tests:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## Deployment Notes

- **Streamlit Community Cloud / Containerized Hosting:**
  - Set `GEMINI_API_KEY` as a secret or environment variable.
  - Set entrypoint to `app.py`.
  - Ensure write access for `CHROMA_PERSIST_DIR` (`.chroma`) and `GRAPH_PERSIST_PATH` (`data/knowledge_graph.json`), or mount persistent storage.
