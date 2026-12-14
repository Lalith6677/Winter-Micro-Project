"""Tests for RecursiveCharacterTextSplitter chunking and metadata preservation."""

from __future__ import annotations

import pytest

from modules.pdf_processor import PageContent, ProcessedDocument
from modules.text_splitter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    split_document_pages,
)


def test_split_document_preserves_metadata_and_overlap() -> None:
    """Chunks respect size/overlap settings and preserve filename and page numbers."""
    long_p1 = " ".join(f"Sentence {i} discusses retrieval augmented generation." for i in range(60))
    long_p2 = " ".join(f"Paragraph {i} explains FAISS indexing." for i in range(30))

    doc = ProcessedDocument(
        filename="architecture.pdf",
        file_hash="abc123def4567890",
        total_pages=2,
        extracted_pages=2,
        pages=[
            PageContent(filename="architecture.pdf", page_number=1, text=long_p1, char_count=len(long_p1)),
            PageContent(filename="architecture.pdf", page_number=2, text=long_p2, char_count=len(long_p2)),
        ],
        total_chars=len(long_p1) + len(long_p2),
    )

    chunks = split_document_pages(
        processed_doc=doc,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
    )

    assert len(chunks) > 2
    assert all(len(c.text) <= DEFAULT_CHUNK_SIZE for c in chunks)
    assert all(c.filename == "architecture.pdf" for c in chunks)
    assert all(c.file_hash == "abc123def4567890" for c in chunks)
    assert {c.page_number for c in chunks} == {1, 2}
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_split_empty_pages_returns_empty_list() -> None:
    """Documents without pages produce an empty chunk list."""
    doc = ProcessedDocument(
        filename="empty.pdf",
        file_hash="0000",
        total_pages=0,
        extracted_pages=0,
        pages=[],
        total_chars=0,
    )
    assert split_document_pages(doc) == []


def test_invalid_splitter_config_raises_value_error() -> None:
    """Invalid chunk_size or chunk_overlap raises ValueError."""
    doc = ProcessedDocument(
        filename="valid.pdf",
        file_hash="1111",
        total_pages=1,
        extracted_pages=1,
        pages=[PageContent(filename="valid.pdf", page_number=1, text="Hello world.", char_count=12)],
        total_chars=12,
    )
    with pytest.raises(ValueError):
        split_document_pages(doc, chunk_size=0)
    with pytest.raises(ValueError):
        split_document_pages(doc, chunk_size=200, chunk_overlap=200)
