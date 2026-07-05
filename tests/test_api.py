from fastapi.testclient import TestClient

import rag_assistant.main as main_module
from rag_assistant.agent.agent import AgentAnswer, SourceChunk


def test_health():
    client = TestClient(main_module.app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ask_endpoint_returns_agent_answer(monkeypatch):
    fake_answer = AgentAnswer(
        answer="Paris",
        used_retrieval=True,
        tool_queries=["capital of France"],
        sources=[
            SourceChunk(source="doc.txt", chunk_index=0, text="Paris is the capital.", distance=0.1)
        ],
    )
    monkeypatch.setattr(main_module, "answer_question", lambda q: fake_answer)

    client = TestClient(main_module.app)
    resp = client.post("/ask", json={"question": "What is the capital of France?"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Paris"
    assert body["used_retrieval"] is True
    assert body["tool_queries"] == ["capital of France"]
    assert body["sources"][0]["source"] == "doc.txt"


def test_ask_endpoint_rejects_empty_question():
    client = TestClient(main_module.app)
    resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 400


def test_upload_document_rejects_unsupported_extension():
    client = TestClient(main_module.app)
    resp = client.post(
        "/documents",
        files={"file": ("malware.exe", b"binary content", "application/octet-stream")},
    )
    assert resp.status_code == 400


def test_upload_document_ingests_supported_file(tmp_path, monkeypatch):
    monkeypatch.setattr(main_module.settings, "upload_dir", str(tmp_path))
    monkeypatch.setattr(main_module, "get_vector_store", lambda: object())
    monkeypatch.setattr(
        main_module,
        "ingest_file",
        lambda path, store: {"source": path.name, "chunks_added": 3},
    )

    client = TestClient(main_module.app)
    resp = client.post(
        "/documents",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )

    assert resp.status_code == 200
    assert resp.json() == {"source": "notes.txt", "chunks_added": 3}
