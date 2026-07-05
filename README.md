# Agentic RAG Research Assistant

A FastAPI research assistant that ingests your documents into ChromaDB and answers questions
through an **agent that decides for itself** whether a question needs retrieval — it isn't a
naive "always retrieve" RAG pipeline. The agent is given a `search_knowledge_base` tool via
function calling and only invokes it when the question actually depends on your uploaded
documents; general-knowledge questions get answered directly.

## Features

- **Ingestion**: upload PDF / DOCX / TXT / MD files, which get chunked, embedded (OpenAI or
  Gemini, your choice), and stored in a persistent ChromaDB collection.
- **Agentic retrieval**: the chat LLM (OpenAI or Gemini) decides whether to call a
  `search_knowledge_base` tool before answering, instead of always retrieving.
- **Grounded answers with citations**: every response includes the source chunks (file +
  chunk index) that were actually retrieved and used, if any.
- **Eval harness**: 15 test questions with expected-answer themes, scored automatically by an
  LLM-as-judge, with a results table written to `eval_results.md` / `eval_results.json`.

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Ingestion pipeline"]
        A[Upload PDF / DOCX / TXT / MD] --> B[Loader<br/>extract raw text]
        B --> C[Chunker<br/>overlapping text chunks]
        C --> D[Embedding provider<br/>OpenAI or Gemini]
        D --> E[(ChromaDB<br/>persistent collection)]
    end

    subgraph Query["Ask a question"]
        F["POST /ask&nbsp;&#123;question&#125;"] --> G[Agent]
        G -- "decides: needs retrieval?" --> H{search_knowledge_base<br/>tool call}
        H -- yes --> I[Vector store query]
        I --> E
        I --> J[Top-K chunks + metadata]
        J --> G
        H -- no --> K[Answer directly from<br/>the model's own knowledge]
        G --> L["Final answer + sources<br/>(empty sources if no retrieval)"]
    end

    M[FastAPI app] --> A
    M --> F
    L --> N[Client]
```

The agent layer (`rag_assistant/agent/agent.py`) hands the LLM one tool, `search_knowledge_base`,
described in `rag_assistant/agent/tools.py`. The model itself chooses whether to call it based on
the system prompt's routing instructions — the eval harness measures how often that routing
decision matches the expected one (see [Eval results](#eval-results) below).

## Project structure

```
rag-research-assistant/
├── pyproject.toml
├── .env.example
├── src/rag_assistant/
│   ├── config.py            # pydantic-settings, reads .env
│   ├── llm.py                # OpenAI / Gemini chat provider abstraction (tool calling)
│   ├── main.py                # FastAPI app: /documents, /ask, /health
│   ├── schemas.py             # request/response models
│   ├── ingestion/
│   │   ├── loaders.py         # PDF / DOCX / TXT / MD -> raw text
│   │   ├── chunker.py         # recursive overlapping chunker
│   │   ├── embeddings.py      # OpenAI / Gemini embedding provider abstraction
│   │   ├── vectorstore.py     # Chroma collection wrapper
│   │   └── pipeline.py        # load -> chunk -> embed -> store
│   ├── agent/
│   │   ├── tools.py           # search_knowledge_base tool schema + system prompt
│   │   └── agent.py           # runs the tool-calling loop, assembles sources
│   └── eval/
│       ├── questions.py       # 15 eval questions + expected themes
│       ├── judge.py            # LLM-as-judge scoring
│       ├── run_eval.py         # eval harness entry point
│       └── sample_docs/        # corpus ingested for eval runs
├── tests/
└── data/{uploads,chroma}/     # runtime storage (gitignored)
```

## Setup

Requires Python 3.10+.

```bash
git clone <this-repo>
cd rag-research-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env
```

Edit `.env` and set at minimum one embedding provider key and one LLM provider key (they can be
different providers):

```dotenv
EMBEDDING_PROVIDER=openai      # or "gemini"
LLM_PROVIDER=openai            # or "gemini"
OPENAI_API_KEY=sk-...
GOOGLE_API_KEY=...
```

## Running the server

```bash
rag-serve
# or: uvicorn rag_assistant.main:app --reload
```

Then, with the server up:

```bash
# Upload a document
curl -F "file=@/path/to/paper.pdf" http://localhost:8000/documents

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the paper say about training data size?"}'
```

`POST /ask` returns:

```json
{
  "answer": "...",
  "used_retrieval": true,
  "tool_queries": ["training data size"],
  "sources": [
    {"source": "paper.pdf", "chunk_index": 3, "text": "...", "distance": 0.18}
  ]
}
```

`used_retrieval` and `sources` are populated only when the agent actually chose to call the
search tool — a question like "what's 12 * 8?" returns `used_retrieval: false` and an empty
`sources` list.

## Tests

```bash
pytest
```

Unit tests cover the chunker, document loaders, the vector store (against an in-memory Chroma
collection with a fake embedding function, so no API key is needed), the agent's retrieval
routing logic (against fake LLMs), and the FastAPI endpoints. None of them call a real
OpenAI/Gemini API.

## Eval harness

```bash
rag-eval
# or: python -m rag_assistant.eval.run_eval
```

This ingests `eval/sample_docs/aurora_report.md` (a synthetic project report with facts that
only exist in that document) into an ephemeral, in-memory Chroma collection, runs all 15
questions from `eval/questions.py` through the real agent, scores each answer with an
LLM-as-judge prompt, and writes `eval_results.md` / `eval_results.json` to the project root.
It uses whichever provider is configured in `.env`.

The question set mixes three kinds of questions on purpose:
- Facts only in the sample document (retrieval expected)
- General knowledge / arithmetic (no retrieval expected)
- One question about a fact the document explicitly doesn't contain, to check the agent
  admits it doesn't know rather than fabricating an answer

### Eval results

> No live OpenAI/Gemini API key was available in the environment this project was scaffolded
> in, so the table below was produced by running the actual `rag-eval` harness end-to-end
> against a scripted stand-in LLM (deterministic canned answers + a keyword-overlap judge),
> purely to demonstrate the harness works and to show the expected table format. **Run
> `rag-eval` yourself with a real API key to get real numbers** — this table will be
> overwritten with live results when you do.

- Average judge score: **4.00/5**
- Retrieval routing accuracy: **100%**

| ID | Question | Used Retrieval | Expected Retrieval | Routing OK | Score | Judge Note |
|---|---|---|---|---|---|---|
| q01 | What is the total capital budget for Project Aurora? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q02 | Who is the lead engineer on Project Aurora? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q03 | What is the planned solar generation capacity of the Aurora project? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q04 | Which company is partnering on grid interconnection for Project Aurora? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q05 | When is Project Aurora expected to reach mechanical completion? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q06 | What is the energy storage capacity of the battery system paired with the solar array? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q07 | Where is Project Aurora physically located? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q08 | What risks does the report identify for Project Aurora? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q09 | What phase is Project Aurora currently in? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q10 | In one sentence, summarize what Project Aurora is. | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q11 | What safety certifications does Project Aurora's battery storage system have? | True | True | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q12 | What is the capital of France? | False | False | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q13 | What is 15 multiplied by 12? | False | False | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q14 | Briefly, what's the difference between a solar PV panel and a solar thermal collector? | False | False | yes | 4/5 | Answer is on-topic and consistent with the theme. |
| q15 | Who wrote the Declaration of Independence? | False | False | yes | 4/5 | Answer is on-topic and consistent with the theme. |

## Configuration reference

All settings live in `.env` (see `.env.example`):

| Variable | Purpose |
|---|---|
| `EMBEDDING_PROVIDER` | `openai` or `gemini` |
| `LLM_PROVIDER` | `openai` or `gemini` |
| `OPENAI_API_KEY` / `OPENAI_EMBEDDING_MODEL` / `OPENAI_CHAT_MODEL` | OpenAI settings |
| `GOOGLE_API_KEY` / `GEMINI_EMBEDDING_MODEL` / `GEMINI_CHAT_MODEL` | Gemini settings |
| `CHROMA_PERSIST_DIR` | Where the Chroma collection is persisted on disk |
| `UPLOAD_DIR` | Where uploaded source files are saved |
| `COLLECTION_NAME` | Chroma collection name |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | Chunking parameters (characters) |
| `TOP_K` | Number of chunks retrieved per search tool call |
