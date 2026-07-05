"""Agent layer: decides whether a question needs retrieval, executes the
search tool on demand via the LLM's own tool call, and returns the answer
together with whatever source chunks were actually used."""
from __future__ import annotations

from dataclasses import dataclass

from ..ingestion.vectorstore import RetrievedChunk, VectorStore, get_vector_store
from ..llm import ChatLLM, get_chat_llm
from .tools import SEARCH_TOOL_SCHEMA, SYSTEM_PROMPT


@dataclass
class SourceChunk:
    source: str
    chunk_index: int
    text: str
    distance: float


@dataclass
class AgentAnswer:
    answer: str
    used_retrieval: bool
    tool_queries: list[str]
    sources: list[SourceChunk]


def answer_question(
    question: str,
    store: VectorStore | None = None,
    llm: ChatLLM | None = None,
) -> AgentAnswer:
    store = store or get_vector_store()
    llm = llm or get_chat_llm()

    collected: list[RetrievedChunk] = []

    def tool_executor(query: str) -> str:
        chunks = store.query(query)
        collected.extend(chunks)
        if not chunks:
            return "No relevant passages were found in the knowledge base."
        return "\n\n".join(
            f"[source: {c.source}, chunk {c.chunk_index}]\n{c.text}" for c in chunks
        )

    result = llm.answer_with_optional_tool(
        system_prompt=SYSTEM_PROMPT,
        question=question,
        tool_schema=SEARCH_TOOL_SCHEMA,
        tool_executor=tool_executor,
    )

    sources = [
        SourceChunk(source=c.source, chunk_index=c.chunk_index, text=c.text, distance=c.distance)
        for c in collected
    ]
    return AgentAnswer(
        answer=result.answer,
        used_retrieval=result.used_tool,
        tool_queries=result.tool_queries,
        sources=sources,
    )
