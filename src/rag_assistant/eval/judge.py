"""LLM-as-judge scoring for eval answers."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from ..llm import ChatLLM

JUDGE_PROMPT_TEMPLATE = """You are grading an AI research assistant's answer for correctness and
relevance. You are not grading style or verbosity.

Question:
{question}

Themes the answer is expected to cover (a correct answer should match the substance of this,
not necessarily the exact wording):
{expected_theme}

The assistant's actual answer:
{answer}

Score the answer from 1 to 5:
5 = fully correct and covers the expected theme
4 = mostly correct, minor omission or imprecision
3 = partially correct, missing significant substance
2 = largely incorrect or off-topic but not fabricated nonsense
1 = incorrect, contradicts the theme, or fabricates specifics it couldn't know

Respond with ONLY a JSON object, no other text, in this exact form:
{{"score": <integer 1-5>, "justification": "<one sentence>"}}
"""


@dataclass
class JudgeResult:
    score: int
    justification: str


def judge_answer(judge_llm: ChatLLM, question: str, expected_theme: str, answer: str) -> JudgeResult:
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question, expected_theme=expected_theme, answer=answer
    )
    raw = judge_llm.simple_complete(prompt)
    return _parse_judge_response(raw)


def _parse_judge_response(raw: str) -> JudgeResult:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return JudgeResult(score=0, justification=f"Could not parse judge response: {raw!r}")
    try:
        data = json.loads(match.group(0))
        return JudgeResult(score=int(data["score"]), justification=str(data["justification"]))
    except (json.JSONDecodeError, KeyError, ValueError):
        return JudgeResult(score=0, justification=f"Could not parse judge response: {raw!r}")
