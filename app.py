"""Intelligent PDF Question Answering System - Streamlit Web Application."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import streamlit as st

from modules.embeddings import EmbeddingModelError, EmbeddingService
from modules.pdf_processor import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFProcessingError,
    ScannedPDFError,
    extract_text_from_pdf,
)
from modules.qa_chain import (
    DEFAULT_TOP_K,
    LLMGenerationError,
    MissingAPIKeyError,
    QAChainError,
    answer_question,
)
from modules.text_splitter import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, split_document_pages
from modules.vector_store import SessionVectorStore, VectorStoreError
from utils.helpers import (
    MAX_FILE_SIZE_MB,
    SUPPORTED_GEMINI_MODELS,
    FileValidationError,
    format_file_size,
    generate_session_id,
    get_gemini_api_key,
    get_gemini_model,
)

st.set_page_config(
    page_title="DocuMind | Intelligent PDF Q&A",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Clean website palette */
    .stApp {
        background-color: #f8fafc;
        color: #0f172a;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1080px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 65%, #312e81 100%);
        color: #f8fafc;
        padding: 1.5rem 1.85rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        border: 1px solid #334155;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.7rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 0.96rem;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .metric-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #0f172a;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .surface-card {
        background-color: #ffffff;
        border: 1px solid #cbd5e1;
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .step-box {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        height: 100%;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .step-title {
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.35rem;
        font-size: 0.96rem;
    }
    .step-desc {
        color: #475569;
        font-size: 0.88rem;
        line-height: 1.48;
    }
    .citation-card {
        background-color: #f8fafc;
        border-left: 3px solid #4f46e5;
        border-radius: 8px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.65rem;
        border-top: 1px solid #e2e8f0;
        border-right: 1px solid #e2e8f0;
        border-bottom: 1px solid #e2e8f0;
    }
    .citation-meta {
        font-size: 0.82rem;
        font-weight: 700;
        color: #312e81;
        margin-bottom: 0.35rem;
    }
    .citation-text {
        font-size: 0.86rem;
        color: #334155;
        line-height: 1.5;
        white-space: pre-wrap;
    }
    .doc-pill {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.55rem 0.75rem;
        margin-bottom: 0.4rem;
    }
    .doc-title {
        font-weight: 600;
        font-size: 0.86rem;
        color: #0f172a;
        word-break: break-word;
    }
    .doc-sub {
        font-size: 0.76rem;
        color: #475569;
        margin-top: 0.15rem;
    }
</style>
"""


@st.cache_resource(show_spinner="Loading embedding model (all-MiniLM-L6-v2)...")
def get_embedding_service() -> EmbeddingService:
    """Initialize and cache the SentenceTransformer embedding service once."""
    return EmbeddingService()


def init_session_state(embedding_dim: int) -> None:
    """Initialize isolated per-session state containers."""
    if "session_id" not in st.session_state:
        st.session_state.session_id = generate_session_id()
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = SessionVectorStore(
            dimension=embedding_dim,
            session_id=st.session_state.session_id,
        )
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "handled_upload_ids" not in st.session_state:
        st.session_state.handled_upload_ids = set()
    if "doc_previews" not in st.session_state:
        st.session_state.doc_previews = {}
    if "upload_notices" not in st.session_state:
        st.session_state.upload_notices = []
    if "session_api_key" not in st.session_state:
        st.session_state.session_api_key = ""
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = get_gemini_model()
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def _get_upload_id(uploaded_file: Any, source_key: str) -> str:
    """Build a stable identifier for an uploaded file instance in Streamlit."""
    file_id = getattr(uploaded_file, "file_id", None)
    if file_id:
        return f"{source_key}:{file_id}"
    return f"{source_key}:{uploaded_file.name}:{getattr(uploaded_file, 'size', 0)}"


def process_uploaded_files(
    uploaded_files: List[Any],
    embedding_service: EmbeddingService,
    vector_store: SessionVectorStore,
    source_key: str,
    force_reprocess: bool = False,
) -> bool:
    """Extract, chunk, embed, and index uploaded PDF files. Returns True if work ran."""
    if force_reprocess:
        for f in uploaded_files:
            st.session_state.handled_upload_ids.discard(_get_upload_id(f, source_key))

    new_files = [
        f
        for f in uploaded_files
        if _get_upload_id(f, source_key) not in st.session_state.handled_upload_ids
    ]
    if not new_files:
        return False

    notices: List[Dict[str, str]] = []
    progress_bar = st.progress(0.0, text="Processing uploaded PDF document(s)...")

    total_files = len(new_files)
    for idx, uploaded_file in enumerate(new_files, start=1):
        upload_id = _get_upload_id(uploaded_file, source_key)
        filename = uploaded_file.name
        file_bytes = uploaded_file.getvalue()

        try:
            def _on_page_progress(current_page: int, total_pages: int) -> None:
                base = (idx - 1) / total_files
                fraction = base + (current_page / max(total_pages, 1)) * (0.5 / total_files)
                progress_bar.progress(
                    min(fraction, 0.95),
                    text=f"Extracting text from '{filename}' (page {current_page}/{total_pages})...",
                )

            processed = extract_text_from_pdf(
                file_bytes=file_bytes,
                filename=filename,
                progress_callback=_on_page_progress,
            )

            if vector_store.has_document(processed.file_hash):
                notices.append(
                    {
                        "level": "info",
                        "message": f"'{filename}' is already indexed in this session.",
                    }
                )
                st.session_state.handled_upload_ids.add(upload_id)
                continue

            progress_bar.progress(
                min((idx - 0.4) / total_files, 0.95),
                text=f"Splitting '{filename}' into semantic chunks...",
            )
            chunks = split_document_pages(
                processed_doc=processed,
                chunk_size=DEFAULT_CHUNK_SIZE,
                chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            )
            if not chunks:
                raise EmptyPDFError(
                    f"No indexable text chunks could be created from '{filename}'."
                )

            progress_bar.progress(
                min((idx - 0.2) / total_files, 0.98),
                text=f"Generating embeddings for {len(chunks)} chunks in '{filename}'...",
            )
            embeddings = embedding_service.embed_texts([chunk.text for chunk in chunks])

            vector_store.add_document(
                file_hash=processed.file_hash,
                filename=filename,
                chunks=chunks,
                embeddings=embeddings,
                total_pages=processed.total_pages,
                extracted_pages=processed.extracted_pages,
                file_size_bytes=len(file_bytes),
            )
            st.session_state.handled_upload_ids.add(upload_id)
            st.session_state.doc_previews[processed.file_hash] = {
                "filename": filename,
                "pages": [
                    {"page": p.page_number, "text": p.text[:1200]}
                    for p in processed.pages[:5]
                ],
                "total_chars": processed.total_chars,
            }

            msg = (
                f"Ready: '{filename}' — extracted {processed.extracted_pages}/{processed.total_pages} "
                f"page(s) and indexed {len(chunks)} chunks."
            )
            if processed.skipped_image_pages:
                skipped_str = ", ".join(str(p) for p in processed.skipped_image_pages[:5])
                if len(processed.skipped_image_pages) > 5:
                    skipped_str += ", ..."
                msg += f" (Image-only pages skipped without OCR: {skipped_str})"
            notices.append({"level": "success", "message": msg})
        except (
            FileValidationError,
            EncryptedPDFError,
            EmptyPDFError,
            ScannedPDFError,
            CorruptedPDFError,
            PDFProcessingError,
            VectorStoreError,
            EmbeddingModelError,
        ) as exc:
            notices.append({"level": "error", "message": str(exc)})
        except Exception as exc:
            notices.append(
                {
                    "level": "error",
                    "message": f"Unexpected error processing '{filename}': {exc}",
                }
            )

    progress_bar.empty()
    st.session_state.upload_notices = notices
    return True


def render_sidebar(
    embedding_service: EmbeddingService,
    vector_store: SessionVectorStore,
) -> tuple[str, str]:
    """Render sidebar controls for API config, model selection, PDF upload, and doc management."""
    with st.sidebar:
        st.markdown("## Document Workspace")
        st.caption(f"Session: `{st.session_state.session_id[:10]}` (isolated)")

        env_api_key = get_gemini_api_key()
        active_api_key = env_api_key or st.session_state.session_api_key.strip()

        if env_api_key:
            st.success("Gemini API key loaded from `.env`.", icon="✅")
        else:
            st.warning("Add `GEMINI_API_KEY` in `.env` or paste it below.", icon="🔑")
            entered_key = st.text_input(
                "Session Gemini API Key",
                value=st.session_state.session_api_key,
                type="password",
                help="Stored only in this browser session. Create a key at https://aistudio.google.com/apikey",
                placeholder="AIza...",
            )
            if entered_key != st.session_state.session_api_key:
                st.session_state.session_api_key = entered_key
                active_api_key = entered_key.strip()

        model_options = list(SUPPORTED_GEMINI_MODELS)
        if st.session_state.selected_model not in model_options:
            model_options.insert(0, st.session_state.selected_model)
        selected_model = st.selectbox(
            "Gemini Model",
            options=model_options,
            index=model_options.index(st.session_state.selected_model),
        )
        st.session_state.selected_model = selected_model

        st.divider()

        st.markdown("### Upload PDFs")
        sidebar_files = st.file_uploader(
            "Add PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
            key="sidebar_uploader",
            help=f"Maximum file size: {MAX_FILE_SIZE_MB} MB per PDF.",
        )

        if sidebar_files:
            did_process = process_uploaded_files(
                uploaded_files=sidebar_files,
                embedding_service=embedding_service,
                vector_store=vector_store,
                source_key="sidebar",
                force_reprocess=False,
            )
            if did_process:
                st.rerun()

            if st.button("Re-process Sidebar PDFs", use_container_width=True):
                process_uploaded_files(
                    uploaded_files=sidebar_files,
                    embedding_service=embedding_service,
                    vector_store=vector_store,
                    source_key="sidebar",
                    force_reprocess=True,
                )
                st.rerun()

        st.divider()

        docs = vector_store.list_documents()
        st.markdown(f"### Indexed Documents ({len(docs)})")

        if not docs:
            st.caption("No documents indexed yet.")
        else:
            for doc in docs:
                col_info, col_btn = st.columns([4, 1.4], vertical_alignment="center")
                with col_info:
                    st.markdown(
                        f"""
                        <div class="doc-pill">
                            <div class="doc-title">📄 {html.escape(doc.filename)}</div>
                            <div class="doc-sub">
                                {doc.total_pages} pages · {doc.chunk_count} chunks · {format_file_size(doc.file_size_bytes)}
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col_btn:
                    if st.button(
                        "Remove",
                        key=f"remove_{doc.file_hash}",
                        use_container_width=True,
                    ):
                        vector_store.remove_document(doc.file_hash)
                        st.session_state.doc_previews.pop(doc.file_hash, None)
                        st.session_state.upload_notices = [
                            {
                                "level": "info",
                                "message": f"Removed '{doc.filename}' from this session.",
                            }
                        ]
                        st.rerun()

        st.divider()

        col_clear_chat, col_reset_all = st.columns(2)
        with col_clear_chat:
            if st.button(
                "Clear Chat",
                use_container_width=True,
                disabled=len(st.session_state.chat_history) == 0,
            ):
                st.session_state.chat_history = []
                st.rerun()
        with col_reset_all:
            if st.button(
                "Clear All",
                use_container_width=True,
                disabled=len(docs) == 0,
            ):
                vector_store.clear()
                st.session_state.handled_upload_ids.clear()
                st.session_state.doc_previews.clear()
                st.session_state.upload_notices = [
                    {"level": "info", "message": "Cleared all indexed documents."}
                ]
                st.rerun()

        return active_api_key, selected_model


def render_metrics(vector_store: SessionVectorStore, model_name: str) -> None:
    """Render summary status cards for the current session."""
    stats = vector_store.get_stats()
    c1, c2, c3, c4 = st.columns(4)
    metrics = [
        (c1, "Indexed PDFs", str(stats["document_count"])),
        (c2, "Processed Pages", str(stats["total_pages"])),
        (c3, "Vector Chunks", str(stats["total_chunks"])),
        (c4, "Gemini Model", model_name),
    ]
    for col, label, value in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{html.escape(value)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_main_upload_portal(
    embedding_service: EmbeddingService,
    vector_store: SessionVectorStore,
) -> None:
    """Render a prominent main-page upload card so users can drop PDFs right away."""
    with st.container(border=True):
        st.markdown("### Upload Your PDF Document(s)")
        st.caption(
            "Drag and drop one or more PDF files below. The system extracts text with PyMuPDF, "
            "creates semantic embeddings with MiniLM-L6-v2, indexes them in FAISS, and answers your "
            "questions using Google Gemini."
        )
        main_files = st.file_uploader(
            "Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="main_uploader",
            label_visibility="collapsed",
        )
        if main_files:
            did_process = process_uploaded_files(
                uploaded_files=main_files,
                embedding_service=embedding_service,
                vector_store=vector_store,
                source_key="main",
                force_reprocess=False,
            )
            if did_process:
                st.rerun()

    st.write("")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(
            """
            <div class="step-box">
                <div class="step-title">1. Instant PDF Processing</div>
                <div class="step-desc">
                    Extracts clean page-by-page text via PyMuPDF and splits it into
                    overlapping 800-character semantic chunks.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="step-box">
                <div class="step-title">2. Hybrid FAISS Retrieval</div>
                <div class="step-desc">
                    Combines <code>all-MiniLM-L6-v2</code> vector search with keyword expansion
                    and adjacent context windows so key sections are never missed.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="step-box">
                <div class="step-title">3. Gemini AI Synthesis</div>
                <div class="step-desc">
                    Generates structured, natural-language answers grounded strictly in your
                    PDFs, complete with source page citations.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_extracted_preview(vector_store: SessionVectorStore) -> None:
    """Allow users to inspect extracted PDF text to confirm successful processing."""
    docs = vector_store.list_documents()
    if not docs or not st.session_state.doc_previews:
        return

    with st.expander("View Processed Document Text Preview", expanded=False):
        for doc in docs:
            preview = st.session_state.doc_previews.get(doc.file_hash)
            if not preview:
                continue
            st.markdown(
                f"**{doc.filename}** — {doc.extracted_pages}/{doc.total_pages} page(s), "
                f"{doc.chunk_count} chunks, {preview['total_chars']:,} extracted characters"
            )
            for page_item in preview["pages"]:
                st.caption(f"Page {page_item['page']} excerpt:")
                st.text(page_item["text"])


def render_citations(citations: List[Dict[str, Any]]) -> None:
    """Render expandable source citation cards below an assistant response."""
    if not citations:
        return

    with st.expander(f"Source Citations ({len(citations)} retrieved passages)", expanded=False):
        for idx, cit in enumerate(citations, start=1):
            st.markdown(
                f"""
                <div class="citation-card">
                    <div class="citation-meta">
                        Source {idx} · 📄 {html.escape(cit['filename'])} · Page {cit['page_number']} · Similarity: {cit['score']:.3f}
                    </div>
                    <div class="citation-text">{html.escape(cit['text'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_suggested_prompts() -> None:
    """Offer quick-start question buttons once documents are indexed."""
    st.markdown("**Suggested Questions:**")
    cols = st.columns(3)
    suggestions = [
        "Summarize this document in clear bullet points.",
        "What is the tech stack / technologies used?",
        "What are the key objectives, architecture, and results?",
    ]
    for col, suggestion in zip(cols, suggestions):
        with col:
            if st.button(suggestion, use_container_width=True):
                st.session_state.pending_prompt = suggestion
                st.rerun()


def main() -> None:
    """Run the Streamlit PDF Question Answering web application."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    try:
        embedding_service = get_embedding_service()
    except EmbeddingModelError as exc:
        st.error(f"Initialization failed: {exc}")
        st.stop()

    init_session_state(embedding_dim=embedding_service.dimension)
    vector_store: SessionVectorStore = st.session_state.vector_store

    active_api_key, model_name = render_sidebar(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    st.markdown(
        """
        <div class="hero-banner">
            <h1>DocuMind — Intelligent PDF Question Answering</h1>
            <p>Upload any PDF and ask questions to get structured, Gemini-powered answers with exact page citations.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_metrics(vector_store=vector_store, model_name=model_name)
    st.write("")

    if not active_api_key:
        st.warning(
            "Gemini API key not configured yet. Add `GEMINI_API_KEY` to `.env` or paste your key "
            "into the sidebar (`Session Gemini API Key`) to ask questions."
        )

    for notice in st.session_state.upload_notices:
        level = notice.get("level", "info")
        msg = notice.get("message", "")
        if level == "success":
            st.success(msg)
        elif level == "error":
            st.error(msg)
        else:
            st.info(msg)

    doc_count = vector_store.get_stats()["document_count"]

    if doc_count == 0:
        render_main_upload_portal(
            embedding_service=embedding_service,
            vector_store=vector_store,
        )
    else:
        render_extracted_preview(vector_store=vector_store)
        if not st.session_state.chat_history and not st.session_state.pending_prompt:
            render_suggested_prompts()

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("citations"):
                render_citations(message["citations"])

    chat_prompt = st.chat_input(
        "Ask any question about your uploaded PDFs...",
        disabled=doc_count == 0,
    )

    prompt = chat_prompt or st.session_state.pending_prompt
    if st.session_state.pending_prompt:
        st.session_state.pending_prompt = None

    if prompt:
        cleaned_prompt = prompt.strip()
        if not cleaned_prompt:
            return

        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        prior_history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_history
        ]

        with st.chat_message("assistant"):
            with st.spinner("Analyzing PDF context and generating Gemini response..."):
                try:
                    response = answer_question(
                        question=cleaned_prompt,
                        vector_store=vector_store,
                        embedding_service=embedding_service,
                        chat_history=prior_history,
                        top_k=DEFAULT_TOP_K,
                        api_key=active_api_key or None,
                        model_name=model_name,
                    )
                    st.markdown(response.answer)
                    serialized_citations = [
                        {
                            "filename": c.filename,
                            "page_number": c.page_number,
                            "score": c.score,
                            "text": c.text,
                            "chunk_id": c.chunk_id,
                        }
                        for c in response.citations
                    ]
                    render_citations(serialized_citations)
                    st.session_state.chat_history.append(
                        {"role": "user", "content": cleaned_prompt}
                    )
                    st.session_state.chat_history.append(
                        {
                            "role": "assistant",
                            "content": response.answer,
                            "citations": serialized_citations,
                        }
                    )
                except MissingAPIKeyError as exc:
                    st.error(
                        f"API key missing: {exc}\n\n"
                        "Generate a key at https://aistudio.google.com/apikey and set "
                        "`GEMINI_API_KEY` in `.env` or the sidebar."
                    )
                except (LLMGenerationError, QAChainError, VectorStoreError, EmbeddingModelError) as exc:
                    st.error(f"Could not generate answer: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error during question answering: {exc}")


if __name__ == "__main__":
    main()
