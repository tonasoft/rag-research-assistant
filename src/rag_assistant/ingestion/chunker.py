"""Split raw document text into overlapping chunks for embedding.

Uses a recursive splitter: tries to break on paragraph boundaries first,
falling back to sentences, then words, then raw characters, so chunks stay
close to chunk_size without cutting mid-sentence unless forced to.
"""
from __future__ import annotations

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split_on(text: str, separator: str) -> list[str]:
    if separator == "":
        return list(text)
    return text.split(separator)


def _recursive_split(text: str, chunk_size: int, separators: list[str]) -> list[str]:
    if len(text) <= chunk_size:
        return [text] if text else []

    separator, *rest_separators = separators
    pieces = _split_on(text, separator)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = current + separator + piece if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
            if len(piece) > chunk_size:
                if rest_separators:
                    chunks.extend(_recursive_split(piece, chunk_size, rest_separators))
                    current = ""
                else:
                    current = piece
            else:
                current = piece
    if current:
        chunks.append(current)
    return chunks


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 150) -> list[str]:
    """Split text into chunks of roughly `chunk_size` characters with `chunk_overlap`
    characters of context repeated between consecutive chunks."""
    text = text.strip()
    if not text:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    raw_chunks = _recursive_split(text, chunk_size, SEPARATORS)
    raw_chunks = [c.strip() for c in raw_chunks if c.strip()]

    if chunk_overlap == 0 or len(raw_chunks) <= 1:
        return raw_chunks

    overlapped: list[str] = []
    for i, chunk in enumerate(raw_chunks):
        if i == 0:
            overlapped.append(chunk)
            continue
        prev = raw_chunks[i - 1]
        overlap_text = prev[-chunk_overlap:]
        overlapped.append((overlap_text + " " + chunk).strip())
    return overlapped
