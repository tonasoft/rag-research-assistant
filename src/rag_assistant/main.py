from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile

from .agent.agent import answer_question
from .config import settings
from .ingestion.loaders import SUPPORTED_EXTENSIONS
from .ingestion.pipeline import ingest_file
from .ingestion.vectorstore import get_vector_store
from .schemas import (
    AskRequest,
    AskResponse,
    DocumentsListResponse,
    SourceChunkResponse,
    UploadResponse,
)

app = FastAPI(
    title="Agentic RAG Research Assistant",
    description="Upload documents, then ask questions that are answered directly or via retrieval, as the agent decides.",
    version="0.1.0",
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/documents", response_model=UploadResponse)
async def upload_document(file: UploadFile) -> UploadResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / file.filename

    contents = await file.read()
    dest.write_bytes(contents)

    store = get_vector_store()
    result = ingest_file(dest, store)
    return UploadResponse(**result)


@app.get("/documents", response_model=DocumentsListResponse)
def list_documents() -> DocumentsListResponse:
    store = get_vector_store()
    return DocumentsListResponse(
        sources=store.list_sources(), chunk_count=store.document_count()
    )


@app.post("/ask", response_model=AskResponse)
def ask_question(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    result = answer_question(request.question)
    return AskResponse(
        answer=result.answer,
        used_retrieval=result.used_retrieval,
        tool_queries=result.tool_queries,
        sources=[
            SourceChunkResponse(
                source=s.source, chunk_index=s.chunk_index, text=s.text, distance=s.distance
            )
            for s in result.sources
        ],
    )


def run() -> None:
    import uvicorn

    uvicorn.run("rag_assistant.main:app", host="0.0.0.0", port=8000, reload=True)


if __name__ == "__main__":
    run()
