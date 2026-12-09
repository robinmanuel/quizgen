"""Configuration management for QuizGen."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables with defaults."""

    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    gemini_embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    chroma_persist_dir: Path = Path(os.getenv("CHROMA_PERSIST_DIR", ".chroma"))
    graph_persist_path: Path = Path(os.getenv("GRAPH_PERSIST_PATH", "data/knowledge_graph.json"))
    default_chunk_size: int = 800
    default_chunk_overlap: int = 150
    default_top_k: int = 5
    default_graph_hops: int = 1


def get_settings(api_key_override: str | None = None) -> Settings:
    """Return Settings, optionally overriding the Gemini API key."""
    base = Settings()
    if api_key_override is not None and api_key_override.strip():
        return Settings(
            gemini_api_key=api_key_override.strip(),
            gemini_model=base.gemini_model,
            gemini_embedding_model=base.gemini_embedding_model,
            chroma_persist_dir=base.chroma_persist_dir,
            graph_persist_path=base.graph_persist_path,
            default_chunk_size=base.default_chunk_size,
            default_chunk_overlap=base.default_chunk_overlap,
            default_top_k=base.default_top_k,
            default_graph_hops=base.default_graph_hops,
        )
    return base
