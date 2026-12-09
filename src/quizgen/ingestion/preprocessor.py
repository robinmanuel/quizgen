"""Text cleaning, normalization, and overlapping chunking."""

from __future__ import annotations

import re
import unicodedata

from quizgen.models import DocumentChunk, ExtractedDocument


def clean_text(text: str) -> str:
    """Normalize unicode, strip control chars, and collapse redundant whitespace."""
    normalized = unicodedata.normalize("NFKC", text)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_text(
    text: str,
    doc_id: str,
    filename: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    base_metadata: dict | None = None,
) -> list[DocumentChunk]:
    """Split cleaned text into overlapping chunks respecting sentence/paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    length = len(cleaned)
    idx = 0

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            search_start = start + chunk_size // 2
            boundary = max(
                cleaned.rfind("\n\n", search_start, end),
                cleaned.rfind(". ", search_start, end),
                cleaned.rfind("! ", search_start, end),
                cleaned.rfind("? ", search_start, end),
            )
            if boundary != -1:
                end = boundary + (2 if cleaned[boundary : boundary + 2] == "\n\n" else 1)

        piece = cleaned[start:end].strip()
        if piece:
            meta = dict(base_metadata or {})
            meta.update({"doc_id": doc_id, "filename": filename, "chunk_index": idx})
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_chunk_{idx}",
                    doc_id=doc_id,
                    filename=filename,
                    chunk_index=idx,
                    text=piece,
                    char_count=len(piece),
                    metadata=meta,
                )
            )
            idx += 1

        if end >= length:
            break
        next_start = end - chunk_overlap
        start = next_start if next_start > start else end

    return chunks


def preprocess_document(
    doc: ExtractedDocument,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[DocumentChunk]:
    """Clean and chunk an ExtractedDocument."""
    return chunk_text(
        text=doc.text,
        doc_id=doc.metadata.doc_id,
        filename=doc.metadata.filename,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        base_metadata={"file_type": doc.metadata.file_type},
    )
