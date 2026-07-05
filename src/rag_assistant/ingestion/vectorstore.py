"""Thin wrapper around a persistent Chroma collection."""
from __future__ import annotations

import uuid
from dataclasses import dataclass

import chromadb

from ..config import settings
from .embeddings import get_embedding_function


@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_index: int
    distance: float


class VectorStore:
    def __init__(
        self,
        client: chromadb.ClientAPI | None = None,
        collection_name: str | None = None,
    ):
        self._client = client or chromadb.PersistentClient(path=settings.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection_name or settings.collection_name,
            embedding_function=get_embedding_function(),
        )

    def add_document_chunks(self, source: str, chunks: list[str]) -> int:
        if not chunks:
            return 0
        ids = [f"{source}::{i}::{uuid.uuid4().hex[:8]}" for i in range(len(chunks))]
        metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
        self._collection.add(documents=chunks, metadatas=metadatas, ids=ids)
        return len(chunks)

    def query(self, query_text: str, top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or settings.top_k
        if self._collection.count() == 0:
            return []
        top_k = min(top_k, self._collection.count())
        results = self._collection.query(query_texts=[query_text], n_results=top_k)

        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        return [
            RetrievedChunk(
                text=doc,
                source=meta.get("source", "unknown"),
                chunk_index=meta.get("chunk_index", -1),
                distance=dist,
            )
            for doc, meta, dist in zip(documents, metadatas, distances)
        ]

    def document_count(self) -> int:
        return self._collection.count()

    def list_sources(self) -> list[str]:
        data = self._collection.get(include=["metadatas"])
        sources = {m["source"] for m in data.get("metadatas", []) if m}
        return sorted(sources)


def build_ephemeral_store(collection_name: str = "eval") -> VectorStore:
    """An in-memory, non-persisted store — used by the eval harness so runs
    don't depend on or pollute the real document collection."""
    return VectorStore(client=chromadb.EphemeralClient(), collection_name=collection_name)


_store: VectorStore | None = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
