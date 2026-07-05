from pydantic import BaseModel


class UploadResponse(BaseModel):
    source: str
    chunks_added: int


class AskRequest(BaseModel):
    question: str


class SourceChunkResponse(BaseModel):
    source: str
    chunk_index: int
    text: str
    distance: float


class AskResponse(BaseModel):
    answer: str
    used_retrieval: bool
    tool_queries: list[str]
    sources: list[SourceChunkResponse]


class DocumentsListResponse(BaseModel):
    sources: list[str]
    chunk_count: int
