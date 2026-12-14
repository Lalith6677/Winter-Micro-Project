"""FAISS-backed vector storage with hybrid retrieval, neighbor expansion, and session isolation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import faiss
import numpy as np

from modules.text_splitter import DocumentChunk


class VectorStoreError(RuntimeError):
    """Raised when vector index initialization, insertion, or search fails."""


@dataclass(frozen=True)
class IndexedDocumentInfo:
    """Summary metadata for a PDF document stored in the session vector index."""

    file_hash: str
    filename: str
    total_pages: int
    extracted_pages: int
    chunk_count: int
    file_size_bytes: int
    added_at: str


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved chunk paired with its similarity score and 1-based rank."""

    chunk: DocumentChunk
    score: float
    rank: int


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for lightweight lexical matching."""
    return set(re.findall(r"[a-z0-9_+#.-]{2,}", text.lower()))


class SessionVectorStore:
    """In-memory FAISS vector database isolated to a single user session."""

    def __init__(self, dimension: int, session_id: str) -> None:
        if dimension <= 0:
            raise VectorStoreError(f"Invalid vector dimension: {dimension}")
        self.dimension: int = dimension
        self.session_id: str = session_id
        self._index: faiss.IndexFlatIP = self._create_empty_index()
        self._chunks: List[DocumentChunk] = []
        self._vectors: Optional[np.ndarray] = None
        self._documents: Dict[str, IndexedDocumentInfo] = {}

    def _create_empty_index(self) -> faiss.IndexFlatIP:
        """Initialize an empty FAISS inner-product index (cosine similarity on normalized vectors)."""
        try:
            return faiss.IndexFlatIP(self.dimension)
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize FAISS index: {exc}") from exc

    def has_document(self, file_hash: str) -> bool:
        """Return True if a document with the given SHA-256 hash is already indexed."""
        return file_hash in self._documents

    def list_documents(self) -> List[IndexedDocumentInfo]:
        """Return metadata for all documents currently indexed in this session."""
        return list(self._documents.values())

    def add_document(
        self,
        file_hash: str,
        filename: str,
        chunks: List[DocumentChunk],
        embeddings: np.ndarray,
        total_pages: int,
        extracted_pages: int,
        file_size_bytes: int = 0,
    ) -> bool:
        """Add a document's chunks and embeddings to the session FAISS index.

        Returns:
            True if the document was newly added, False if it was already indexed (duplicate).
        """
        if file_hash in self._documents:
            return False

        if not chunks:
            raise VectorStoreError(f"Cannot index '{filename}': no text chunks generated.")

        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape != (len(chunks), self.dimension):
            raise VectorStoreError(
                f"Embedding dimensions mismatch for '{filename}': expected "
                f"({len(chunks)}, {self.dimension}), got {vectors.shape}."
            )

        try:
            self._index.add(vectors)
        except Exception as exc:
            raise VectorStoreError(f"Failed to add vectors to FAISS index: {exc}") from exc

        self._chunks.extend(chunks)
        if self._vectors is None:
            self._vectors = vectors.copy()
        else:
            self._vectors = np.vstack([self._vectors, vectors])

        self._documents[file_hash] = IndexedDocumentInfo(
            file_hash=file_hash,
            filename=filename,
            total_pages=total_pages,
            extracted_pages=extracted_pages,
            chunk_count=len(chunks),
            file_size_bytes=file_size_bytes,
            added_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        )
        return True

    def remove_document(self, file_hash: str) -> bool:
        """Remove a document and rebuild the FAISS index from remaining cached vectors.

        Returns:
            True if the document existed and was removed, False otherwise.
        """
        if file_hash not in self._documents:
            return False

        keep_indices = [
            idx for idx, chunk in enumerate(self._chunks) if chunk.file_hash != file_hash
        ]
        del self._documents[file_hash]

        new_index = self._create_empty_index()
        if keep_indices and self._vectors is not None:
            remaining_chunks = [self._chunks[idx] for idx in keep_indices]
            remaining_vectors = np.ascontiguousarray(
                self._vectors[keep_indices], dtype=np.float32
            )
            try:
                new_index.add(remaining_vectors)
            except Exception as exc:
                raise VectorStoreError(
                    f"Failed to rebuild FAISS index after document removal: {exc}"
                ) from exc
            self._chunks = remaining_chunks
            self._vectors = remaining_vectors
        else:
            self._chunks = []
            self._vectors = None

        self._index = new_index
        return True

    def _validate_query_vector(self, query_embedding: np.ndarray) -> np.ndarray:
        """Normalize query embedding shape and validate dimension."""
        query_vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if query_vec.ndim == 1:
            query_vec = query_vec.reshape(1, -1)
        if query_vec.shape != (1, self.dimension):
            raise VectorStoreError(
                f"Query embedding shape mismatch: expected (1, {self.dimension}), "
                f"got {query_vec.shape}."
            )
        return query_vec

    def similarity_search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """Retrieve the top-k most similar chunks for a query embedding via FAISS."""
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if self._index.ntotal == 0 or not self._chunks:
            return []

        query_vec = self._validate_query_vector(query_embedding)
        effective_k = min(top_k, self._index.ntotal)
        try:
            scores, indices = self._index.search(query_vec, effective_k)
        except Exception as exc:
            raise VectorStoreError(f"FAISS similarity search failed: {exc}") from exc

        results: List[RetrievedChunk] = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self._chunks):
                continue
            results.append(
                RetrievedChunk(
                    chunk=self._chunks[int(idx)],
                    score=float(score),
                    rank=rank,
                )
            )
        return results

    def hybrid_search(
        self,
        query_embedding: np.ndarray,
        query_terms: Sequence[str],
        top_k: int = 5,
        candidate_k: int = 25,
    ) -> List[RetrievedChunk]:
        """Combine FAISS semantic similarity with keyword/synonym matching.

        Prevents paragraphs that merely echo a phrase (e.g., "tech stack") from
        outranking sections that list the actual items (e.g., "Technologies Used: ...").
        """
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if self._index.ntotal == 0 or not self._chunks:
            return []

        query_vec = self._validate_query_vector(query_embedding)
        pool_k = min(max(candidate_k, top_k * 3), self._index.ntotal)
        try:
            scores, indices = self._index.search(query_vec, pool_k)
        except Exception as exc:
            raise VectorStoreError(f"FAISS hybrid search failed: {exc}") from exc

        semantic_by_idx: Dict[int, float] = {}
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self._chunks):
                semantic_by_idx[int(idx)] = float(score)

        # Also evaluate lexical matches across all indexed chunks so key sections aren't missed
        expanded_tokens = set()
        for term in query_terms:
            expanded_tokens.update(_tokenize(term))

        scored_candidates: List[tuple[float, float, int]] = []
        if expanded_tokens:
            # Compute semantic scores for any extra lexical hits using cached vectors if needed
            for idx, chunk in enumerate(self._chunks):
                chunk_tokens = _tokenize(chunk.text)
                overlap = len(expanded_tokens & chunk_tokens)
                if idx not in semantic_by_idx and overlap == 0:
                    continue

                sem_score = semantic_by_idx.get(idx)
                if sem_score is None:
                    if self._vectors is not None:
                        sem_score = float(np.dot(self._vectors[idx], query_vec[0]))
                    else:
                        sem_score = 0.0

                lexical_ratio = min(overlap / max(len(expanded_tokens), 1), 1.0)
                # Blend dense semantic similarity (primary) with lexical coverage boost
                combined = (0.74 * max(sem_score, 0.0)) + (0.26 * lexical_ratio)
                scored_candidates.append((combined, sem_score, idx))
        else:
            for idx, sem_score in semantic_by_idx.items():
                scored_candidates.append((sem_score, sem_score, idx))

        scored_candidates.sort(key=lambda item: item[0], reverse=True)
        top_items = scored_candidates[:top_k]

        return [
            RetrievedChunk(
                chunk=self._chunks[idx],
                score=float(sem_score),
                rank=rank,
            )
            for rank, (_, sem_score, idx) in enumerate(top_items, start=1)
        ]

    def expand_context_chunks(
        self,
        retrieved_chunks: List[RetrievedChunk],
        neighbor_window: int = 1,
        full_doc_threshold: int = 80,
        max_context_chars: int = 75_000,
    ) -> List[RetrievedChunk]:
        """Expand retrieved chunks with neighboring context in reading order.

        For documents up to ~12-15 pages (<= full_doc_threshold chunks and within
        max_context_chars), returns all chunks in page/chunk order so broad queries
        (e.g. 'tech stack', 'summary', 'objectives') never miss items across sections.
        For larger collections, includes +/- neighbor_window chunks around each hit.
        """
        if not self._chunks or not retrieved_chunks:
            return []

        score_by_id = {item.chunk.chunk_id: item.score for item in retrieved_chunks}
        total_chars = sum(len(c.text) for c in self._chunks)

        if len(self._chunks) <= full_doc_threshold and total_chars <= max_context_chars:
            ordered = sorted(
                self._chunks,
                key=lambda c: (c.filename, c.page_number, c.chunk_index),
            )
            return [
                RetrievedChunk(
                    chunk=chunk,
                    score=score_by_id.get(chunk.chunk_id, 0.0),
                    rank=rank,
                )
                for rank, chunk in enumerate(ordered, start=1)
            ]

        by_file_and_index: Dict[tuple[str, int], DocumentChunk] = {
            (c.filename, c.chunk_index): c for c in self._chunks
        }
        selected: Dict[str, DocumentChunk] = {}
        for item in retrieved_chunks:
            c = item.chunk
            for offset in range(-neighbor_window, neighbor_window + 1):
                neighbor = by_file_and_index.get((c.filename, c.chunk_index + offset))
                if neighbor is not None:
                    selected[neighbor.chunk_id] = neighbor

        ordered_selected = sorted(
            selected.values(),
            key=lambda c: (c.filename, c.page_number, c.chunk_index),
        )
        return [
            RetrievedChunk(
                chunk=chunk,
                score=score_by_id.get(chunk.chunk_id, 0.0),
                rank=rank,
            )
            for rank, chunk in enumerate(ordered_selected, start=1)
        ]

    def clear(self) -> None:
        """Remove all documents, chunks, and vectors from this session's store."""
        self._index = self._create_empty_index()
        self._chunks = []
        self._vectors = None
        self._documents = {}

    def get_stats(self) -> Dict[str, Any]:
        """Return aggregate counts for indexed documents, pages, and chunks."""
        total_pages = sum(doc.total_pages for doc in self._documents.values())
        return {
            "session_id": self.session_id,
            "document_count": len(self._documents),
            "total_pages": total_pages,
            "total_chunks": len(self._chunks),
        }
