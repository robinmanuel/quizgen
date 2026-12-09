"""ChromaDB vector indexing and semantic search using Gemini embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb

from quizgen.gemini_client import LLMClient
from quizgen.models import DocumentChunk


class VectorStore:
    """Manages a ChromaDB collection for document chunks."""

    def __init__(
        self,
        collection_name: str = "quizgen_chunks",
        persist_dir: Path | str | None = None,
    ) -> None:
        self.collection_name = collection_name
        if persist_dir is not None:
            path = Path(persist_dir)
            path.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(path))
        else:
            self._client = chromadb.EphemeralClient()
        self._collection = self._client.get_or_create_collection(name=collection_name)

    def count(self) -> int:
        """Return total number of indexed chunks."""
        return self._collection.count()

    def index_chunks(
        self,
        chunks: list[DocumentChunk],
        llm_client: LLMClient,
        batch_size: int = 32,
    ) -> int:
        """Generate embeddings for chunks and upsert them into ChromaDB."""
        if not chunks:
            return 0

        indexed = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            embeddings = llm_client.embed_texts(texts)
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Embedding count mismatch: expected {len(batch)}, got {len(embeddings)}"
                )

            metadatas: list[dict[str, Any]] = [
                {
                    "doc_id": c.doc_id,
                    "filename": c.filename,
                    "chunk_index": c.chunk_index,
                    "char_count": c.char_count,
                }
                for c in batch
            ]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            indexed += len(batch)
        return indexed

    def search(
        self,
        query: str,
        llm_client: LLMClient,
        top_k: int = 5,
    ) -> list[DocumentChunk]:
        """Search for the most semantically relevant chunks."""
        total = self.count()
        if total == 0 or not query.strip():
            return []

        n_results = min(top_k, total)
        query_embedding = llm_client.embed_texts([query])[0]
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        chunks: list[DocumentChunk] = []
        for idx, chunk_id in enumerate(ids):
            meta = dict(metas[idx] or {})
            if idx < len(distances):
                meta["distance"] = distances[idx]
            text = docs[idx] or ""
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=str(meta.get("doc_id", "")),
                    filename=str(meta.get("filename", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=text,
                    char_count=len(text),
                    metadata=meta,
                )
            )
        return chunks

    def clear(self) -> None:
        """Delete and recreate the collection."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(name=self.collection_name)

