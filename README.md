# DocuMind — Intelligent PDF Question Answering System

A modular, production-structured **Retrieval-Augmented Generation (RAG)** web application built with Python, Streamlit, PyMuPDF, LangChain text splitters, SentenceTransformers (`all-MiniLM-L6-v2`), FAISS, and the Google Gemini API (`google-genai`). Users can upload one or multiple PDF documents, ask natural-language and follow-up questions, and receive grounded, context-aware answers backed by page-level source citations.

---

## 1. Project Overview

**DocuMind** enables interactive question answering over PDF documents without relying on unverified model memory. When documents are uploaded, the system extracts and cleans text page-by-page, splits it into overlapping semantic chunks with full provenance metadata, computes dense vector embeddings locally, and indexes them inside a session-isolated FAISS vector database. At query time, the system retrieves the top 5 most relevant document passages and instructs Google Gemini (`gemini-4-hydrogen`) to synthesize a concise answer strictly from those passages, displaying verifiable citations below every reply.

---

## 2. Problem Statement

Large Language Models (LLMs) alone cannot inspect private or newly uploaded PDFs and often suffer from **hallucinations**—fabricating plausible-sounding facts when asked about niche, proprietary, or unfamiliar material. Manually reading long multi-page reports, manuals, or research papers to locate specific facts is slow and error-prone. Organizations and individuals need an assistant that:
- Searches across multiple PDFs instantaneously.
- Answers strictly from verified document evidence.
- Shows exact filenames, page numbers, and source excerpts for auditability.

---

## 3. Objectives

- Accept single or multiple PDF uploads with strict type, size, corruption, encryption, and scanned-PDF checks.
- Extract and normalize page-level text while preserving filenames and 1-based page numbers.
- Split documents into overlapping 800-character chunks (`150`-character overlap) using `RecursiveCharacterTextSplitter`.
- Generate 384-dimensional normalized embeddings using `all-MiniLM-L6-v2` (cached once per process).
- Store and search embeddings efficiently in a per-session FAISS index (`IndexFlatIP`) with instant document removal and duplicate prevention.
- Generate grounded answers via the official Google Gen AI SDK (`google-genai`) with explicit anti-hallucination system instructions.
- Provide a modern conversational Streamlit dashboard with follow-up support, expandable source citations, and graceful error handling.

---

## 4. Technologies Used

| Layer | Technology | Purpose |
|---|---|---|
| **Language** | Python 3.11+ | Core runtime and type-safe modular codebase |
| **Frontend / UI** | Streamlit | Interactive dashboard, file uploader, and conversational chat UI |
| **PDF Extraction** | PyMuPDF (`pymupdf`) | High-speed page-level text extraction, image/encryption detection |
| **Text Chunking** | `langchain-text-splitters` | `RecursiveCharacterTextSplitter` for context-preserving chunks |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Local 384-dimensional dense sentence embeddings |
| **Vector Database** | FAISS (`faiss-cpu`) | Fast cosine similarity search via normalized inner product |
| **LLM** | Google Gemini API (`google-genai` SDK, `gemini-4-hydrogen`) | Grounded answer generation via the Interactions API |
| **Configuration & Math** | `python-dotenv`, `NumPy` | Environment management and contiguous `float32` vector arrays |
| **Testing** | `pytest` | Automated unit and integration tests |

---

## 5. System Architecture

```
PDF Upload (Streamlit Sidebar)
   │
   ▼
File Validation (helpers.py) ──► Type, size (<=50 MB), %PDF header, SHA-256 hash
   │
   ▼
PDF Text Extraction & Cleaning (pdf_processor.py) ──► PyMuPDF page-by-page + OCR check
   │
   ▼
Text Chunking (text_splitter.py) ──► RecursiveCharacterTextSplitter (800 chars, 150 overlap)
   │
   ▼
Embedding Generation (embeddings.py) ──► all-MiniLM-L6-v2 (384-d L2-normalized float32)
   │
   ▼
FAISS Vector Storage (vector_store.py) ──► Per-session IndexFlatIP + metadata store
   │
   ═══════════════════════════════════════════════════════════════════════════════
   │
User Question (Streamlit Chat)
   │
   ▼
Follow-Up Query Contextualization (qa_chain.py)
   │
   ▼
Query Embedding (embeddings.py) ──► Same all-MiniLM-L6-v2 model
   │
   ▼
Similarity Search (vector_store.py) ──► Top 5 most relevant chunks
   │
   ▼
Grounded Answer Generation (qa_chain.py) ──► Gemini Interactions API + strict system prompt
   │
   ▼
Answer + Expandable Source Citations (Filename, Page Number, Similarity Score, Excerpt)
```

---

## 6. Explanation of Retrieval-Augmented Generation (RAG)

**Retrieval-Augmented Generation (RAG)** combines information retrieval with LLM text generation:
1. **Retrieval**: Instead of stuffing entire PDFs into an LLM prompt (which is expensive and hits context noise), the user's question is matched against a vector index to pull only the **top 5 most relevant passages**.
2. **Augmentation**: Those retrieved passages—labeled with their source PDF filename and page number—are injected directly into the LLM prompt.
3. **Generation**: The LLM is strictly instructed to answer *only* using the retrieved context and to admit when the context lacks sufficient information. This drastically reduces hallucinations and keeps responses verifiable.

---

## 7. Explanation of Embeddings and Vector Databases

- **Vector Embeddings**: An embedding model (`all-MiniLM-L6-v2`) maps text into a fixed-length numerical vector (384 floating-point numbers) in semantic space. Sentences with similar meanings land close together even if they use different wording (e.g., *"photovoltaic cells"* and *"solar electricity"*).
- **Vector Database (FAISS)**: **FAISS (Facebook AI Similarity Search)** stores these `float32` vectors in an optimized index (`IndexFlatIP` with L2-normalized vectors, equivalent to exact cosine similarity). When a user asks a question, FAISS computes similarity scores against all stored chunk vectors in milliseconds and returns the top-k nearest neighbors along with their metadata.

---

## 8. Project Folder Structure

```text
intelligent-pdf-qa/
│
├── app.py                      # Streamlit UI, session management, and workflow orchestration
├── requirements.txt            # Python package dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Git ignore rules (.env, .venv, data, caches)
├── README.md                   # Complete project documentation
│
├── modules/
│   ├── __init__.py
│   ├── pdf_processor.py        # PyMuPDF extraction, text cleaning, OCR/encryption detection
│   ├── text_splitter.py        # RecursiveCharacterTextSplitter with metadata preservation
│   ├── embeddings.py           # Cached all-MiniLM-L6-v2 embedding service
│   ├── vector_store.py         # Per-session FAISS index, search, and document removal
│   └── qa_chain.py             # Query contextualization, Gemini Interactions API & citations
│
├── utils/
│   ├── __init__.py
│   └── helpers.py              # Env loading, API key check, file validation, SHA-256 hashing
│
├── data/
│   └── .gitkeep                # Placeholder for optional local runtime data
│
└── tests/
    ├── test_pdf_processor.py   # Validation, multi-page, empty, encrypted, scanned, corrupted tests
    ├── test_text_splitter.py   # Chunk size, overlap, and metadata preservation tests
    └── test_vector_store.py    # Embeddings, FAISS, multi-PDF, removal, isolation, and QA tests
```

---

## 9. Installation Instructions

### Prerequisites
- **Python 3.11 or higher** (`python --version` or `python3 --version`)
- Internet access for initial package installation, downloading `all-MiniLM-L6-v2`, and calling the Gemini API.

### Step 1: Navigate to the project directory
```bash
cd intelligent-pdf-qa
```

### Step 2: Create and activate a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 10. Gemini API Configuration

1. Visit **Google AI Studio**: https://aistudio.google.com/apikey
2. Sign in with your Google account and click **Create API key**.
3. Copy `.env.example` to `.env`:

   **macOS / Linux:**
   ```bash
   cp .env.example .env
   ```

   **Windows (Command Prompt):**
   ```cmd
   copy .env.example .env
   ```

   **Windows (PowerShell):**
   ```powershell
   Copy-Item .env.example .env
   ```

4. Edit `.env` and replace `your_gemini_api_key_here` with your real API key:
   ```env
   GEMINI_API_KEY=AIzaSy...your_actual_key...
   GEMINI_MODEL=gemini-4-hydrogen
   ```

> **Security Note:** `.env` is listed in `.gitignore`. Never commit API keys or hardcode secrets in source files. You may also enter a temporary session-only key directly in the app sidebar if `.env` is not yet configured.

---

## 11. How to Run the Application

### Launch the Streamlit Web App
With your virtual environment activated inside `intelligent-pdf-qa/`:

```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

### Run the Automated Test Suite
```bash
pytest tests -v
```

*(On Windows/macOS/Linux, ensure you run from inside `intelligent-pdf-qa/` with the virtual environment activated, or prefix with `PYTHONPATH=.` on macOS/Linux.)*

---

## 12. Example Questions and Expected Behavior

| Scenario | User Action / Question | Expected System Behavior |
|---|---|---|
| **In-document fact** | Upload `apollo_spec.pdf` and ask: *"What efficiency did Project Apollo achieve?"* | Answers *"92% efficiency"* with inline citation `[apollo_spec.pdf, Page 1]` and expandable chunk proof below. |
| **Follow-up question** | Immediately ask: *"What are its limitations?"* | Combines prior topic context with the follow-up to retrieve Page 2 chunks and lists the limitations accurately. |
| **Out-of-scope question** | Ask: *"Who won the 1998 FIFA World Cup?"* | States clearly that the uploaded documents do not contain sufficient information to answer the question. |
| **Scanned PDF upload** | Upload an image-only scanned PDF | Detects near-zero extractable text with embedded images and displays a clear notice that OCR is required. |
| **Remove a document** | Click **Remove** next to a PDF in the sidebar | Deletes all vectors/chunks for that document from FAISS; subsequent queries cannot retrieve its content. |

---

## 13. Limitations

- **Scanned / Image-Only PDFs**: PyMuPDF extracts embedded text layers only; scanned PDFs without an OCR text layer cannot be indexed until pre-processed with an OCR tool (e.g., Tesseract or Adobe OCR).
- **Complex Tables & Charts**: Multi-column layouts or visual charts inside PDFs lose some visual structure during plain-text extraction.
- **Session-Scoped Index**: For strict user session privacy, the FAISS vector store lives in memory per Streamlit session and resets if the server restarts or the browser tab starts a fresh session.
- **API Dependency**: Answer generation requires network access and a valid `GEMINI_API_KEY` subject to Google Gemini API rate limits.

---

## 14. Future Enhancements

- Automatic **OCR fallback** (using Tesseract or Gemini multimodal document understanding) for scanned PDFs.
- Optional persistent vector storage (saving/loading FAISS indexes per workspace).
- Hybrid retrieval combining **BM25 keyword search** with dense FAISS vector search plus cross-encoder reranking.
- Streaming token-by-token responses in the Streamlit chat bubble (`stream=True` in `client.interactions.create`).
- Side-by-side PDF page preview highlighting the exact cited paragraph.
