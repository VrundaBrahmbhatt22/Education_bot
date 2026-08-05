"""Character-based text chunking for extracted StudyMate PDF pages."""

from __future__ import annotations

import hashlib
from typing import TypedDict


class DocumentPage(TypedDict):
    """A page of text extracted from an uploaded document."""

    source: str
    page_number: int
    text: str


class TextChunk(TypedDict):
    """A smaller text unit that keeps its original page information."""

    chunk_id: str
    source: str
    page_number: int
    chunk_index: int
    text: str


def _find_natural_end(text: str, start: int, proposed_end: int) -> int:
    """Move a proposed chunk end to a nearby sentence or word boundary."""
    if proposed_end >= len(text):
        return len(text)

    # Only inspect the final part of the proposed chunk. This keeps chunk sizes
    # reasonably consistent while avoiding awkward cuts whenever possible.
    search_distance = min(120, max(20, (proposed_end - start) // 5))
    search_start = max(start + 1, proposed_end - search_distance)
    search_area = text[search_start:proposed_end]

    sentence_candidates: list[int] = []
    for boundary in ("\n\n", ". ", "? ", "! "):
        position = search_area.rfind(boundary)
        if position != -1:
            # End after sentence punctuation, but before following whitespace.
            boundary_end = search_start + position + (1 if boundary != "\n\n" else 0)
            sentence_candidates.append(boundary_end)

    if sentence_candidates:
        return max(sentence_candidates)

    space_position = search_area.rfind(" ")
    if space_position != -1:
        return search_start + space_position

    return proposed_end


def _find_next_start(text: str, proposed_start: int, previous_start: int) -> int:
    """Avoid beginning the next chunk in the middle of a word when possible."""
    if proposed_start >= len(text) or proposed_start <= previous_start:
        return min(max(previous_start + 1, proposed_start), len(text))

    if text[proposed_start - 1].isspace() or text[proposed_start].isspace():
        return proposed_start

    # Moving forward slightly may reduce overlap by a few characters, but it
    # produces a cleaner chunk that starts with a complete word.
    next_space = text.find(" ", proposed_start, min(len(text), proposed_start + 40))
    if next_space != -1:
        return next_space + 1

    return proposed_start


def _create_chunk_id(
    source: str,
    page_number: int,
    chunk_index: int,
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> str:
    """Create a deterministic ID from the chunk content, origin, and settings."""
    identity = "\x1f".join(
        (
            source,
            str(page_number),
            str(chunk_index),
            str(chunk_size),
            str(chunk_overlap),
            text,
        )
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def chunk_document_pages(
    pages: list[DocumentPage],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split page records into overlapping, page-aware character chunks.

    Chunking is performed separately for every page, so each result keeps an
    accurate source filename and page number. Empty or whitespace-only page
    text is ignored.

    Args:
        pages: Extracted PDF page dictionaries to divide into smaller pieces.
        chunk_size: Preferred maximum number of characters in each chunk.
        chunk_overlap: Approximate number of characters repeated between chunks.

    Returns:
        A list of chunk dictionaries with deterministic IDs and source metadata.

    Raises:
        ValueError: If the chunk size or overlap settings are invalid.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be zero or greater.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    chunks: list[TextChunk] = []

    for page in pages:
        page_text = page["text"].strip()
        if not page_text:
            continue

        start = 0
        chunk_index = 0

        while start < len(page_text):
            proposed_end = min(start + chunk_size, len(page_text))
            end = _find_natural_end(page_text, start, proposed_end)

            # Stripping removes boundary whitespace without changing the content.
            chunk_text = page_text[start:end].strip()
            if chunk_text:
                chunk_id = _create_chunk_id(
                    source=page["source"],
                    page_number=page["page_number"],
                    chunk_index=chunk_index,
                    text=chunk_text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "source": page["source"],
                        "page_number": page["page_number"],
                        "chunk_index": chunk_index,
                        "text": chunk_text,
                    }
                )
                chunk_index += 1

            if end >= len(page_text):
                break

            proposed_start = max(0, end - chunk_overlap)
            start = _find_next_start(page_text, proposed_start, start)

    return chunks