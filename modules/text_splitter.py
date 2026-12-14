"""Text chunking with metadata preservation using LangChain text splitters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from modules.pdf_processor import ProcessedDocument

DEFAULT_CHUNK_SIZE: int = 800
DEFAULT_CHUNK_OVERLAP: int = 150


@dataclass(frozen=True)
class DocumentChunk:
    """A single chunk of document text paired with source provenance metadata."""

    chunk_id: str
    text: str
    filename: str
    page_number: int
    chunk_index: int
    file_hash: str
    metadata: Dict[str, Any]


def create_text_splitter(
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> RecursiveCharacterTextSplitter:
    """Create a configured RecursiveCharacterTextSplitter instance."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and strictly less than chunk_size.")

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
        is_separator_regex=False,
    )


def split_document_pages(
    processed_doc: ProcessedDocument,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[DocumentChunk]:
    """Split extracted PDF pages into overlapping chunks while preserving metadata.

    Args:
        processed_doc: Output of `extract_text_from_pdf`.
        chunk_size: Maximum character length per chunk (default: 800).
        chunk_overlap: Overlap in characters between adjacent chunks (default: 150).

    Returns:
        List of `DocumentChunk` objects containing text and page/file metadata.
    """
    if not processed_doc.pages:
        return []

    splitter = create_text_splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: List[DocumentChunk] = []
    global_chunk_index = 0

    for page in processed_doc.pages:
        split_texts = splitter.split_text(page.text)
        for text_piece in split_texts:
            cleaned_piece = text_piece.strip()
            if not cleaned_piece:
                continue

            chunk_id = (
                f"{processed_doc.file_hash[:12]}"
                f"_p{page.page_number}"
                f"_c{global_chunk_index}"
            )
            metadata = {
                "filename": processed_doc.filename,
                "page_number": page.page_number,
                "chunk_index": global_chunk_index,
                "file_hash": processed_doc.file_hash,
                "total_pages": processed_doc.total_pages,
            }
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    text=cleaned_piece,
                    filename=processed_doc.filename,
                    page_number=page.page_number,
                    chunk_index=global_chunk_index,
                    file_hash=processed_doc.file_hash,
                    metadata=metadata,
                )
            )
            global_chunk_index += 1

    return chunks
