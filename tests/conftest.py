import hashlib
import uuid

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings


class FakeEmbeddingFunction(EmbeddingFunction):
    """Deterministic, network-free stand-in for a real embedding model.

    Vectors are derived from a hash of the text, so identical text always
    yields the identical vector -- good enough to exercise Chroma's
    add/query plumbing without hitting OpenAI/Gemini in unit tests.
    """

    def __init__(self, dim: int = 8):
        self._dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            digest = hashlib.md5(text.encode("utf-8")).digest()
            vectors.append([b / 255.0 for b in digest[: self._dim]])
        return vectors

    @staticmethod
    def name() -> str:
        return "fake"


@pytest.fixture
def fake_embedding_function():
    return FakeEmbeddingFunction()


@pytest.fixture
def vector_store(monkeypatch, fake_embedding_function):
    from rag_assistant.ingestion import vectorstore as vectorstore_module

    monkeypatch.setattr(
        vectorstore_module, "get_embedding_function", lambda: fake_embedding_function
    )
    # Chroma's in-process ephemeral backend is shared per-process, so each
    # test needs its own collection name to avoid leaking documents across tests.
    return vectorstore_module.build_ephemeral_store(collection_name=f"test-{uuid.uuid4().hex}")
