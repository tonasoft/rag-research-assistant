"""Eval harness entry point.

Ingests the sample corpus into an ephemeral (in-memory, non-persisted) vector
store, runs every question in `questions.py` through the agent, scores each
answer with an LLM-as-judge, and writes a results table to eval_results.md
and eval_results.json at the project root, plus prints a summary table.

Usage:
    rag-eval
    python -m rag_assistant.eval.run_eval
"""
from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

from ..agent.agent import answer_question
from ..ingestion.pipeline import ingest_file
from ..ingestion.vectorstore import build_ephemeral_store
from ..llm import get_chat_llm
from .judge import judge_answer
from .questions import QUESTIONS

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SAMPLE_DOCS_DIR = Path(__file__).resolve().parent / "sample_docs"


def _truncate(text: str, limit: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _print_console_table(console: Console, rows: list[dict]) -> None:
    table = Table(title="RAG Assistant Eval Results", show_lines=True)
    table.add_column("ID")
    table.add_column("Question", overflow="fold", max_width=30)
    table.add_column("Retrieval\n(used/expected)")
    table.add_column("Routing OK")
    table.add_column("Score")
    table.add_column("Judge note", overflow="fold", max_width=40)

    for row in rows:
        table.add_row(
            row["id"],
            row["question"],
            f"{row['used_retrieval']}/{row['expected_retrieval']}",
            "OK" if row["routing_correct"] else "MISS",
            f"{row['score']}/5",
            row["justification"],
        )
    console.print(table)


def _write_markdown(rows: list[dict], avg_score: float, routing_accuracy: float) -> Path:
    lines = [
        "# Eval Results",
        "",
        f"- Average judge score: **{avg_score:.2f}/5**",
        f"- Retrieval routing accuracy: **{routing_accuracy:.0%}**",
        "",
        "| ID | Question | Used Retrieval | Expected Retrieval | Routing OK | Score | Judge Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['id']} | {row['question']} | {row['used_retrieval']} | "
            f"{row['expected_retrieval']} | {'yes' if row['routing_correct'] else 'no'} | "
            f"{row['score']}/5 | {_truncate(row['justification'], 120)} |"
        )
    out_path = PROJECT_ROOT / "eval_results.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _write_json(rows: list[dict]) -> Path:
    out_path = PROJECT_ROOT / "eval_results.json"
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    console = Console()

    store = build_ephemeral_store()
    doc_paths = sorted(SAMPLE_DOCS_DIR.glob("*.md"))
    for doc_path in doc_paths:
        ingest_file(doc_path, store)
    console.print(f"Ingested {len(doc_paths)} sample document(s) into an ephemeral store.\n")

    llm = get_chat_llm()

    rows: list[dict] = []
    for q in QUESTIONS:
        result = answer_question(q.question, store=store, llm=llm)
        judge_result = judge_answer(llm, q.question, q.expected_theme, result.answer)
        rows.append(
            {
                "id": q.id,
                "question": q.question,
                "answer": result.answer,
                "used_retrieval": result.used_retrieval,
                "expected_retrieval": q.expects_retrieval,
                "routing_correct": result.used_retrieval == q.expects_retrieval,
                "score": judge_result.score,
                "justification": judge_result.justification,
            }
        )

    avg_score = sum(r["score"] for r in rows) / len(rows)
    routing_accuracy = sum(r["routing_correct"] for r in rows) / len(rows)

    _print_console_table(console, rows)
    md_path = _write_markdown(rows, avg_score, routing_accuracy)
    json_path = _write_json(rows)

    console.print(f"\nAverage judge score: {avg_score:.2f}/5")
    console.print(f"Retrieval routing accuracy: {routing_accuracy:.0%}")
    console.print(f"\nWrote {md_path} and {json_path}")


if __name__ == "__main__":
    main()
