"""Document ingestion and text/metadata extraction for PDF, DOCX, and TXT."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import BinaryIO

from docx import Document as DocxDocument
from pypdf import PdfReader

from quizgen.models import DocumentMetadata, ExtractedDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _compute_doc_id(filename: str, raw_bytes: bytes) -> str:
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    stem = Path(filename).stem.lower().replace(" ", "_")[:24]
    return f"{stem}_{digest}"


def extract_from_bytes(filename: str, raw_bytes: bytes) -> ExtractedDocument:
    """Extract text and metadata from raw file bytes."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not raw_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    doc_id = _compute_doc_id(filename, raw_bytes)

    if ext == ".pdf":
        text, page_count, extra = _extract_pdf(io.BytesIO(raw_bytes))
    elif ext == ".docx":
        text, page_count, extra = _extract_docx(io.BytesIO(raw_bytes))
    else:
        text, page_count, extra = _extract_txt(raw_bytes)

    stripped = text.strip()
    if not stripped:
        raise ValueError(f"No readable text could be extracted from '{filename}'.")

    metadata = DocumentMetadata(
        doc_id=doc_id,
        filename=filename,
        file_type=ext.lstrip("."),
        page_count=page_count,
        char_count=len(stripped),
        word_count=len(stripped.split()),
        extra=extra,
    )
    return ExtractedDocument(metadata=metadata, text=stripped)


def extract_from_path(path: str | Path) -> ExtractedDocument:
    """Extract text and metadata from a local file path."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return extract_from_bytes(file_path.name, file_path.read_bytes())


def _extract_pdf(stream: BinaryIO) -> tuple[str, int, dict[str, object]]:
    reader = PdfReader(stream)
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"[Page {idx}]\n{page_text.strip()}")
    raw_meta = reader.metadata or {}
    extra = {
        "pdf_title": str(raw_meta.get("/Title", "")) if raw_meta.get("/Title") else "",
        "pdf_author": str(raw_meta.get("/Author", "")) if raw_meta.get("/Author") else "",
    }
    return "\n\n".join(pages), len(reader.pages), extra


def _extract_docx(stream: BinaryIO) -> tuple[str, int, dict[str, object]]:
    doc = DocxDocument(stream)
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                paragraphs.append(" | ".join(cells))
    extra = {"paragraph_count": len(doc.paragraphs), "table_count": len(doc.tables)}
    return "\n\n".join(paragraphs), max(1, len(paragraphs) // 25 + 1), extra


def _extract_txt(raw_bytes: bytes) -> tuple[str, int, dict[str, object]]:
    try:
        text = raw_bytes.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="replace")
        encoding = "latin-1"
    line_count = text.count("\n") + 1
    return text, max(1, line_count // 50 + 1), {"encoding": encoding, "line_count": line_count}
