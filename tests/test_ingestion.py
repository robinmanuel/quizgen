"""Unit tests for document ingestion, text extraction, and preprocessing."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
from docx import Document as DocxDocument

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from quizgen.ingestion import (  # noqa: E402
    chunk_text,
    clean_text,
    extract_from_bytes,
    preprocess_document,
)


def test_extract_txt_metadata_and_content() -> None:
    content = b"GraphRAG combines knowledge graphs with vector search.\nSecond line."
    doc = extract_from_bytes("notes.txt", content)
    assert doc.metadata.filename == "notes.txt"
    assert doc.metadata.file_type == "txt"
    assert doc.metadata.word_count == 9
    assert "GraphRAG combines knowledge graphs" in doc.text


def test_extract_docx_paragraphs_and_tables() -> None:
    docx_doc = DocxDocument()
    docx_doc.add_paragraph("NetworkX is a Python package for complex networks.")
    table = docx_doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "ChromaDB"
    table.cell(0, 1).text = "Vector Store"

    buf = io.BytesIO()
    docx_doc.save(buf)

    extracted = extract_from_bytes("arch.docx", buf.getvalue())
    assert extracted.metadata.file_type == "docx"
    assert "NetworkX is a Python package" in extracted.text
    assert "ChromaDB | Vector Store" in extracted.text


def test_extract_unsupported_or_empty_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_from_bytes("image.png", b"123")
    with pytest.raises(ValueError, match="empty"):
        extract_from_bytes("empty.txt", b"")


def test_clean_text_and_chunking() -> None:
    raw = "Hello   world!\r\n\r\n\r\nThis is sentence one. This is sentence two. This is sentence three."
    cleaned = clean_text(raw)
    assert "   " not in cleaned
    assert "\r" not in cleaned
    assert "\n\n\n" not in cleaned

    chunks = chunk_text(cleaned, doc_id="doc1", filename="sample.txt", chunk_size=45, chunk_overlap=10)
    assert len(chunks) >= 2
    assert all(c.doc_id == "doc1" for c in chunks)
    assert chunks[0].chunk_id == "doc1_chunk_0"


def test_preprocess_document() -> None:
    doc = extract_from_bytes("study.txt", b"Sentence one. " * 40)
    chunks = preprocess_document(doc, chunk_size=120, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(c.metadata["file_type"] == "txt" for c in chunks)
