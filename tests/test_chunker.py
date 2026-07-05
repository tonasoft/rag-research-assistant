import pytest

from rag_assistant.ingestion.chunker import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_short_text_returns_single_chunk():
    text = "short text"
    assert chunk_text(text, chunk_size=1000, chunk_overlap=100) == [text]


def test_long_text_is_split_into_multiple_chunks():
    text = "word " * 500
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=50)
    assert len(chunks) > 1
    # each chunk is at most chunk_size plus the prepended overlap slice
    assert all(len(c) <= 200 + 50 + 1 for c in chunks)


def test_consecutive_chunks_share_overlap_text():
    text = ". ".join(f"Sentence number {i} here" for i in range(50))
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    for prev, curr in zip(chunks, chunks[1:]):
        assert curr.startswith(prev[-20:])


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        chunk_text("x" * 10, chunk_size=50, chunk_overlap=50)
