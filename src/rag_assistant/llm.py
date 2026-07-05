"""Chat LLM provider abstraction with tool-calling support.

Both providers expose the same shape so the agent layer (see agent/agent.py)
can stay provider-agnostic: given a system prompt, a question, one tool
schema, and a callable that executes that tool, return a final answer plus
whether the tool was actually used.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable

from .config import settings

MAX_TOOL_ROUNDS = 3


@dataclass
class ToolCallResult:
    answer: str
    used_tool: bool
    tool_queries: list[str] = field(default_factory=list)


class ChatLLM(ABC):
    @abstractmethod
    def answer_with_optional_tool(
        self,
        system_prompt: str,
        question: str,
        tool_schema: dict,
        tool_executor: Callable[[str], str],
    ) -> ToolCallResult:
        """Let the model decide whether to call `tool_schema`. If it does,
        `tool_executor(query)` is invoked with the model-chosen query string
        and its return value is fed back as the tool result. Returns the
        final natural-language answer."""

    @abstractmethod
    def simple_complete(self, prompt: str) -> str:
        """Single-turn completion with no tools, used by the eval judge."""


class OpenAIChatLLM(ChatLLM):
    def __init__(self, api_key: str, model: str):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self._model = model

    def answer_with_optional_tool(
        self,
        system_prompt: str,
        question: str,
        tool_schema: dict,
        tool_executor: Callable[[str], str],
    ) -> ToolCallResult:
        tools = [{"type": "function", "function": tool_schema}]
        messages: list[dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]
        tool_queries: list[str] = []
        used_tool = False

        for _ in range(MAX_TOOL_ROUNDS):
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return ToolCallResult(
                    answer=message.content or "", used_tool=used_tool, tool_queries=tool_queries
                )

            messages.append(message.model_dump(exclude_unset=True))
            for call in message.tool_calls:
                args = json.loads(call.function.arguments or "{}")
                query = args.get("query", question)
                tool_queries.append(query)
                used_tool = True
                result_text = tool_executor(query)
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result_text}
                )

        final = self._client.chat.completions.create(model=self._model, messages=messages)
        return ToolCallResult(
            answer=final.choices[0].message.content or "",
            used_tool=used_tool,
            tool_queries=tool_queries,
        )

    def simple_complete(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model, messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content or ""


class GeminiChatLLM(ChatLLM):
    def __init__(self, api_key: str, model: str):
        import google.generativeai as genai

        genai.configure(api_key=api_key)
        self._genai = genai
        self._model_name = model

    def answer_with_optional_tool(
        self,
        system_prompt: str,
        question: str,
        tool_schema: dict,
        tool_executor: Callable[[str], str],
    ) -> ToolCallResult:
        model = self._genai.GenerativeModel(
            self._model_name,
            system_instruction=system_prompt,
            tools=[{"function_declarations": [tool_schema]}],
        )
        chat = model.start_chat()
        response = chat.send_message(question)

        tool_queries: list[str] = []
        used_tool = False

        for _ in range(MAX_TOOL_ROUNDS):
            function_call = self._extract_function_call(response)
            if function_call is None:
                return ToolCallResult(
                    answer=response.text, used_tool=used_tool, tool_queries=tool_queries
                )

            used_tool = True
            args = dict(function_call.args)
            query = args.get("query", question)
            tool_queries.append(query)
            result_text = tool_executor(query)

            response = chat.send_message(
                self._genai.protos.Content(
                    parts=[
                        self._genai.protos.Part(
                            function_response=self._genai.protos.FunctionResponse(
                                name=function_call.name, response={"result": result_text}
                            )
                        )
                    ]
                )
            )
        return ToolCallResult(answer=response.text, used_tool=used_tool, tool_queries=tool_queries)

    @staticmethod
    def _extract_function_call(response):
        try:
            parts = response.candidates[0].content.parts
        except (IndexError, AttributeError):
            return None
        for part in parts:
            function_call = getattr(part, "function_call", None)
            if function_call and function_call.name:
                return function_call
        return None

    def simple_complete(self, prompt: str) -> str:
        model = self._genai.GenerativeModel(self._model_name)
        response = model.generate_content(prompt)
        return response.text


def get_chat_llm() -> ChatLLM:
    if settings.llm_provider == "gemini":
        return GeminiChatLLM(settings.google_api_key, settings.gemini_chat_model)
    if settings.llm_provider == "openai":
        return OpenAIChatLLM(settings.openai_api_key, settings.openai_chat_model)
    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
