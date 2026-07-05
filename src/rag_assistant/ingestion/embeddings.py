"""Embedding provider abstraction. Supports OpenAI and Gemini; selectable via
EMBEDDING_PROVIDER in .env. Returned objects satisfy Chroma's EmbeddingFunction
protocol: __call__(input: list[str]) -> list[list[float]].
"""
from __future__ import annotations

from chromadb import EmbeddingFunction, Documents, Embeddings

from ..config import settings


class OpenAIEmbeddingFunction(EmbeddingFunction):
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def __call__(self, input: Documents) -> Embeddings:
        response = self._client.embeddings.create(model=self._model, input=list(input))
        return [item.embedding for item in response.data]

    @staticmethod
    def name() -> str:
        return "openai"


class GeminiEmbeddingFunction(EmbeddingFunction):
    def __init__(self, api_key: str, model: str):
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self._genai = genai
        self._model = model

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: list[list[float]] = []
        for text in input:
            result = self._genai.embed_content(model=self._model, content=text)
            embeddings.append(result["embedding"])
        return embeddings

    @staticmethod
    def name() -> str:
        return "gemini"


def get_embedding_function() -> EmbeddingFunction:
    if settings.embedding_provider == "gemini":
        return GeminiEmbeddingFunction(settings.google_api_key, settings.gemini_embedding_model)
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddingFunction(settings.openai_api_key, settings.openai_embedding_model)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {settings.embedding_provider!r}")
