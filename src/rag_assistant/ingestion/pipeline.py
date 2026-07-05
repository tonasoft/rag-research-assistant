"""End-to-end ingestion: load -> chunk -> embed -> store."""
from __future__ import annotations

from pathlib import Path

from ..config import settings
from .chunker import chunk_text
from .loaders import load_text
from .vectorstore import VectorStore


def ingest_file(file_path: str | Path, store: VectorStore) -> dict:
    path = Path(file_path)
    text = load_text(path)
    chunks = chunk_text(text, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    added = store.add_document_chunks(source=path.name, chunks=chunks)
    return {"source": path.name, "chunks_added": added}
