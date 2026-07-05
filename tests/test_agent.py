from rag_assistant.agent.agent import answer_question
from rag_assistant.llm import ChatLLM, ToolCallResult


class DirectAnswerLLM(ChatLLM):
    """Simulates the model deciding it doesn't need retrieval."""

    def answer_with_optional_tool(self, system_prompt, question, tool_schema, tool_executor):
        return ToolCallResult(answer="42", used_tool=False, tool_queries=[])

    def simple_complete(self, prompt):
        raise NotImplementedError


class ToolCallingLLM(ChatLLM):
    """Simulates the model choosing to call the search tool exactly once."""

    def __init__(self, query: str):
        self._query = query

    def answer_with_optional_tool(self, system_prompt, question, tool_schema, tool_executor):
        tool_result_text = tool_executor(self._query)
        return ToolCallResult(
            answer=f"Based on retrieval: {tool_result_text}",
            used_tool=True,
            tool_queries=[self._query],
        )

    def simple_complete(self, prompt):
        raise NotImplementedError


def test_answer_question_without_retrieval_has_no_sources(vector_store):
    result = answer_question("What is 6 times 7?", store=vector_store, llm=DirectAnswerLLM())

    assert result.answer == "42"
    assert result.used_retrieval is False
    assert result.tool_queries == []
    assert result.sources == []


def test_answer_question_with_retrieval_collects_sources(vector_store):
    vector_store.add_document_chunks("doc.txt", ["Paris is the capital of France."])

    result = answer_question(
        "What is the capital of France?", store=vector_store, llm=ToolCallingLLM(query="capital")
    )

    assert result.used_retrieval is True
    assert result.tool_queries == ["capital"]
    assert len(result.sources) == 1
    assert result.sources[0].source == "doc.txt"
    assert result.sources[0].text == "Paris is the capital of France."


def test_answer_question_with_retrieval_but_no_matches(vector_store):
    result = answer_question("anything", store=vector_store, llm=ToolCallingLLM(query="whatever"))

    assert result.used_retrieval is True
    assert result.sources == []
