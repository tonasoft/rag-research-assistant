import pytest

from rag_assistant.ingestion.loaders import load_text


def test_load_txt_file(tmp_path):
    file_path = tmp_path / "note.txt"
    file_path.write_text("hello from a text file", encoding="utf-8")
    assert load_text(file_path) == "hello from a text file"


def test_load_md_file(tmp_path):
    file_path = tmp_path / "note.md"
    file_path.write_text("# Heading\n\nBody text", encoding="utf-8")
    assert load_text(file_path) == "# Heading\n\nBody text"


def test_unsupported_extension_raises(tmp_path):
    file_path = tmp_path / "note.exe"
    file_path.write_bytes(b"binary")
    with pytest.raises(ValueError):
        load_text(file_path)
