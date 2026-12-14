"""Tests for embeddings, FAISS vector storage, multi-PDF retrieval, removal, and QA."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pymupdf
import pytest

from modules.embeddings import EmbeddingService
from modules.pdf_processor import extract_text_from_pdf
from modules.qa_chain import (
    SYSTEM_INSTRUCTION,
    MissingAPIKeyError,
    answer_question,
    build_retrieval_query,
)
from modules.text_splitter import split_document_pages
from modules.vector_store import SessionVectorStore


def _make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    try:
        for text in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text, fontsize=11)
        return doc.tobytes()
    finally:
        doc.close()


class _RecordingInteractionsClient:
    """Minimal test double verifying exact prompt, model, and system instruction sent to Gemini."""

    def __init__(self, reply_text: str) -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, Any]] = []
        self.interactions = self

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return SimpleNamespace(status="completed", output_text=self.reply_text)


@pytest.fixture(scope="module")
def embedding_service() -> EmbeddingService:
    """Load the all-MiniLM-L6-v2 model once for the test module."""
    return EmbeddingService()


def _index_pdf(
    pdf_bytes: bytes,
    filename: str,
    embedding_service: EmbeddingService,
    store: SessionVectorStore,
) -> str:
    processed = extract_text_from_pdf(pdf_bytes, filename)
    chunks = split_document_pages(processed)
    vectors = embedding_service.embed_texts([c.text for c in chunks])
    store.add_document(
        file_hash=processed.file_hash,
        filename=filename,
        chunks=chunks,
        embeddings=vectors,
        total_pages=processed.total_pages,
        extracted_pages=processed.extracted_pages,
        file_size_bytes=len(pdf_bytes),
    )
    return processed.file_hash


def test_embedding_generation_dimensions(embedding_service: EmbeddingService) -> None:
    """Scenario 6: Chunk and query embeddings share consistent 384-d float32 shape."""
    chunk_vecs = embedding_service.embed_texts(
        ["Quantum computing uses qubits.", "FAISS performs vector similarity search."]
    )
    query_vec = embedding_service.embed_query("How does FAISS work?")

    assert chunk_vecs.dtype == np.float32
    assert chunk_vecs.shape == (2, embedding_service.dimension)
    assert query_vec.dtype == np.float32
    assert query_vec.shape == (1, embedding_service.dimension)
    assert embedding_service.dimension == 384


def test_multi_pdf_storage_retrieval_and_removal(embedding_service: EmbeddingService) -> None:
    """Scenarios 2, 7, and 11: Multi-PDF indexing, retrieval, duplicate skip, and removal."""
    store = SessionVectorStore(dimension=embedding_service.dimension, session_id="sess-test-1")

    pdf_a = _make_pdf(
        [
            "Solar panels convert sunlight into electricity using photovoltaic cells.",
            "Net metering credits solar owners for excess electricity sent to the grid.",
        ]
    )
    pdf_b = _make_pdf(
        [
            "PostgreSQL supports ACID transactions and B-tree indexes for relational queries.",
            "Vacuuming reclaims dead tuples in PostgreSQL tables.",
        ]
    )

    hash_a = _index_pdf(pdf_a, "solar_energy.pdf", embedding_service, store)
    hash_b = _index_pdf(pdf_b, "postgres_internals.pdf", embedding_service, store)

    # Duplicate PDF must not be added twice
    processed_a_dup = extract_text_from_pdf(pdf_a, "solar_energy_copy.pdf")
    chunks_dup = split_document_pages(processed_a_dup)
    vecs_dup = embedding_service.embed_texts([c.text for c in chunks_dup])
    added_dup = store.add_document(
        file_hash=processed_a_dup.file_hash,
        filename="solar_energy_copy.pdf",
        chunks=chunks_dup,
        embeddings=vecs_dup,
        total_pages=processed_a_dup.total_pages,
        extracted_pages=processed_a_dup.extracted_pages,
    )
    assert added_dup is False
    assert store.get_stats()["document_count"] == 2

    # Retrieve solar-related query
    q_solar = embedding_service.embed_query("How do photovoltaic cells generate electricity?")
    hits_solar = store.similarity_search(q_solar, top_k=5)
    assert len(hits_solar) > 0
    assert hits_solar[0].chunk.filename == "solar_energy.pdf"
    assert hits_solar[0].chunk.page_number == 1

    # Remove solar_energy.pdf and verify its chunks are no longer retrievable
    removed = store.remove_document(hash_a)
    assert removed is True
    assert store.get_stats()["document_count"] == 1
    hits_after_removal = store.similarity_search(q_solar, top_k=5)
    assert all(hit.chunk.file_hash != hash_a for hit in hits_after_removal)
    assert all(hit.chunk.filename == "postgres_internals.pdf" for hit in hits_after_removal)

    # Remove remaining PDF -> empty index
    assert store.remove_document(hash_b) is True
    assert store.similarity_search(q_solar, top_k=5) == []


def test_session_isolation(embedding_service: EmbeddingService) -> None:
    """Documents indexed in one session are completely isolated from another session."""
    store_1 = SessionVectorStore(dimension=embedding_service.dimension, session_id="session-alpha")
    store_2 = SessionVectorStore(dimension=embedding_service.dimension, session_id="session-beta")

    pdf_1 = _make_pdf(["Alpha session confidential budget is 4.2 million dollars."])
    _index_pdf(pdf_1, "alpha_budget.pdf", embedding_service, store_1)

    q_vec = embedding_service.embed_query("What is the budget?")
    assert len(store_1.similarity_search(q_vec, top_k=5)) == 1
    assert store_2.similarity_search(q_vec, top_k=5) == []


def test_qa_pipeline_grounded_unanswered_and_followup(
    embedding_service: EmbeddingService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenarios 8, 9, and 10: Answerable, unanswerable, follow-up, and missing API key checks."""
    store = SessionVectorStore(dimension=embedding_service.dimension, session_id="sess-qa")
    pdf_bytes = _make_pdf(
        [
            "Project Apollo launched in 2024 with a thermal battery achieving 92% efficiency.",
            "Limitations of Project Apollo include high manufacturing cost and 18 kg weight.",
        ]
    )
    _index_pdf(pdf_bytes, "apollo_spec.pdf", embedding_service, store)

    # Missing API key detection when env is unset
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        answer_question(
            question="What efficiency did Project Apollo achieve?",
            vector_store=store,
            embedding_service=embedding_service,
        )

    # Scenario 8: Answer exists in PDF
    client_in_doc = _RecordingInteractionsClient(
        "Project Apollo achieved 92% efficiency using a thermal battery [apollo_spec.pdf, Page 1]."
    )
    res_found = answer_question(
        question="What efficiency did Project Apollo achieve?",
        vector_store=store,
        embedding_service=embedding_service,
        model_name="gemini-4-hydrogen",
        client=client_in_doc,
    )
    assert "92%" in res_found.answer
    assert len(res_found.citations) == 2
    assert res_found.citations[0].filename == "apollo_spec.pdf"
    assert res_found.citations[0].page_number == 1
    assert client_in_doc.calls[0]["system_instruction"] == SYSTEM_INSTRUCTION
    assert client_in_doc.calls[0]["model"] == "gemini-4-hydrogen"
    assert "92% efficiency" in client_in_doc.calls[0]["input"]

    # Scenario 9: Answer does not exist in PDF
    client_not_found = _RecordingInteractionsClient(
        "The uploaded documents do not contain sufficient information to answer the question."
    )
    res_missing = answer_question(
        question="Who won the 1998 World Cup?",
        vector_store=store,
        embedding_service=embedding_service,
        model_name="gemini-4-hydrogen",
        client=client_not_found,
    )
    assert "do not contain sufficient information" in res_missing.answer
    assert len(res_missing.citations) > 0

    # Scenario 10: Follow-up question incorporates prior topic into retrieval query
    history = [
        {"role": "user", "content": "Tell me about Project Apollo."},
        {"role": "assistant", "content": res_found.answer},
    ]
    expanded_query = build_retrieval_query("What are its limitations?", chat_history=history)
    assert "Project Apollo" in expanded_query
    assert "limitations" in expanded_query

    client_followup = _RecordingInteractionsClient(
        "Its limitations are high manufacturing cost and 18 kg weight [apollo_spec.pdf, Page 2]."
    )
    res_followup = answer_question(
        question="What are its limitations?",
        vector_store=store,
        embedding_service=embedding_service,
        chat_history=history,
        model_name="gemini-4-hydrogen",
        client=client_followup,
    )
    assert "18 kg" in res_followup.answer
    assert res_followup.citations[0].page_number == 2


def test_hybrid_search_and_context_expansion_for_tech_stack(
    embedding_service: EmbeddingService,
) -> None:
    """Asking for 'tech stack' retrieves the Technologies Used section, not just phrase mentions."""
    store = SessionVectorStore(dimension=embedding_service.dimension, session_id="sess-hybrid")
    pages = [
        "Introduction: Choosing the right tech stack is important for modern software projects.",
        "Motivation: Manual reading of large documents is slow and tedious.",
        "Technologies Used: Python 3.11, Streamlit frontend, PyMuPDF for PDF extraction, "
        "LangChain text splitters, all-MiniLM-L6-v2 embeddings, FAISS vector database, and Google Gemini API.",
    ]
    # Pad with extra pages so store exceeds full_doc_threshold (80) and exercises hybrid + neighbor expansion
    for idx in range(4, 90):
        pages.append(f"Appendix section {idx}: general operational notes and deployment checklist.")

    pdf_bytes = _make_pdf(pages)
    _index_pdf(pdf_bytes, "project_report.pdf", embedding_service, store)

    client = _RecordingInteractionsClient(
        "- **Language:** Python 3.11\n- **Frontend:** Streamlit\n- **Vector DB:** FAISS"
    )
    res = answer_question(
        question="What is the tech stack?",
        vector_store=store,
        embedding_service=embedding_service,
        top_k=5,
        model_name="gemini-4-hydrogen",
        client=client,
    )

    sent_prompt = client.calls[0]["input"]
    assert "PyMuPDF" in sent_prompt
    assert "FAISS vector database" in sent_prompt
    assert "Google Gemini API" in sent_prompt
    assert any(c.page_number == 3 for c in res.citations)
