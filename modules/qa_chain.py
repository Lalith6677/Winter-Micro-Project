"""Retrieval-augmented question answering using Google Gemini API (google-genai SDK)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from modules.embeddings import EmbeddingService
from modules.vector_store import RetrievedChunk, SessionVectorStore
from utils.helpers import get_gemini_api_key, get_gemini_model

SYSTEM_INSTRUCTION: str = (
    "You are an intelligent PDF assistant. Answer questions strictly using the "
    "information provided in the retrieved document context. Do not invent facts "
    "or use unsupported external knowledge. If the answer cannot be found in the "
    "provided context, clearly state that the uploaded documents do not contain "
    "sufficient information to answer the question. Provide relevant source "
    "document names and page numbers."
)

DEFAULT_TOP_K: int = 5
FOLLOW_UP_CUES = re.compile(
    r"\b(it|its|they|them|their|this|that|these|those|above|previous|more|elaborate|"
    r"explain|clarify|why|how so|what about|limitations|example|examples|details)\b",
    re.IGNORECASE,
)

QUERY_SYNONYM_MAP: Dict[str, List[str]] = {
    "tech stack": [
        "technologies", "technology", "tools", "frameworks", "libraries",
        "software", "packages", "dependencies", "stack", "language",
        "database", "llm", "frontend", "backend", "api",
    ],
    "technology stack": [
        "tech stack", "technologies", "tools", "frameworks", "libraries",
        "software", "packages", "dependencies", "language", "database",
    ],
    "technologies": [
        "tech stack", "tools", "frameworks", "libraries", "software", "stack",
    ],
    "architecture": [
        "pipeline", "workflow", "system design", "components", "modules", "diagram",
    ],
    "methodology": [
        "workflow", "steps", "approach", "method", "process", "pipeline",
    ],
    "objectives": [
        "goals", "aims", "purpose", "scope", "objective",
    ],
    "limitations": [
        "drawbacks", "challenges", "constraints", "disadvantages", "risks",
    ],
    "advantages": [
        "benefits", "strengths", "pros", "features",
    ],
    "summary": [
        "overview", "abstract", "introduction", "conclusion", "highlights",
    ],
    "summarize": [
        "overview", "abstract", "introduction", "conclusion", "summary",
    ],
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "whom", "whose", "where", "when", "why", "how", "in", "on", "at", "to",
    "for", "of", "with", "from", "by", "about", "into", "through", "does",
    "do", "did", "can", "could", "would", "should", "will", "this", "that",
    "these", "those", "it", "its", "be", "been", "being", "give", "tell",
    "me", "list", "show", "explain", "describe", "please", "used", "use",
}


class QAChainError(RuntimeError):
    """Base error for retrieval and answer generation failures."""


class MissingAPIKeyError(QAChainError):
    """Raised when GEMINI_API_KEY is missing or unset."""


class LLMGenerationError(QAChainError):
    """Raised when the Gemini API request fails or returns an invalid response."""


@dataclass(frozen=True)
class Citation:
    """Source attribution for a retrieved text chunk supporting an answer."""

    filename: str
    page_number: int
    score: float
    text: str
    chunk_id: str


@dataclass
class QAResponse:
    """Complete answer payload including grounded response text and source citations."""

    answer: str
    citations: List[Citation] = field(default_factory=list)
    model_used: str = ""
    standalone_query: str = ""
    retrieved_count: int = 0


def create_gemini_client(api_key: Optional[str] = None) -> genai.Client:
    """Create an official Google Gen AI SDK client using environment or provided key."""
    resolved_key = (api_key or "").strip() or get_gemini_api_key()
    if not resolved_key:
        raise MissingAPIKeyError(
            "Missing GEMINI_API_KEY. Set GEMINI_API_KEY in your .env file or "
            "environment variables. You can generate a key at https://aistudio.google.com/apikey."
        )
    return genai.Client(api_key=resolved_key)


def build_retrieval_query(
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """Expand short or referential follow-up questions using recent user context."""
    cleaned_q = (question or "").strip()
    if not cleaned_q:
        raise ValueError("Question cannot be empty.")

    if not chat_history:
        return cleaned_q

    recent_user_turns = [
        msg["content"].strip()
        for msg in chat_history
        if msg.get("role") == "user" and msg.get("content", "").strip()
    ]
    if not recent_user_turns:
        return cleaned_q

    word_count = len(cleaned_q.split())
    if word_count <= 9 or FOLLOW_UP_CUES.search(cleaned_q):
        last_topic = recent_user_turns[-1]
        if last_topic.lower() != cleaned_q.lower():
            return f"{last_topic} | Follow-up: {cleaned_q}"

    return cleaned_q


def extract_query_terms(question: str) -> List[str]:
    """Extract informative keywords and domain synonyms for hybrid retrieval."""
    lowered = question.lower()
    raw_tokens = re.findall(r"[a-z0-9_+#.-]{2,}", lowered)
    terms: List[str] = [tok for tok in raw_tokens if tok not in STOPWORDS]

    for trigger, synonyms in QUERY_SYNONYM_MAP.items():
        if trigger in lowered:
            terms.extend(synonyms)

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_terms: List[str] = []
    for t in terms:
        if t not in seen:
            seen.add(t)
            unique_terms.append(t)
    return unique_terms


def expand_semantic_query(retrieval_query: str, query_terms: List[str]) -> str:
    """Build an enriched query string for dense embedding when domain synonyms apply."""
    lowered = retrieval_query.lower()
    extra_hints: List[str] = []
    for trigger, synonyms in QUERY_SYNONYM_MAP.items():
        if trigger in lowered:
            extra_hints.extend(synonyms[:6])
    if not extra_hints:
        return retrieval_query
    return f"{retrieval_query} ({' '.join(dict.fromkeys(extra_hints))})"


def format_context_for_prompt(context_chunks: List[RetrievedChunk]) -> str:
    """Format context chunks into a numbered block with document and page metadata."""
    blocks: List[str] = []
    for idx, item in enumerate(context_chunks, start=1):
        chunk = item.chunk
        blocks.append(
            f"[Passage {idx} | File: {chunk.filename} | Page: {chunk.page_number}]\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def format_chat_history(
    chat_history: Optional[List[Dict[str, str]]],
    max_turns: int = 4,
) -> str:
    """Format recent conversation messages to help resolve follow-up references."""
    if not chat_history:
        return ""

    recent = chat_history[-(max_turns * 2) :]
    lines: List[str] = []
    for msg in recent:
        role = msg.get("role", "user").capitalize()
        content = (msg.get("content") or "").strip()
        if content:
            lines.append(f"{role}: {content}")
    return "\n".join(lines)


def _extract_interaction_text(interaction: Any) -> str:
    """Extract generated text from a Google Gen AI Interaction response."""
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    steps = getattr(interaction, "steps", None) or []
    collected: List[str] = []
    for step in steps:
        if getattr(step, "type", None) == "model_output":
            for content_item in getattr(step, "content", None) or []:
                if getattr(content_item, "type", None) == "text":
                    text_val = getattr(content_item, "text", None)
                    if isinstance(text_val, str) and text_val.strip():
                        collected.append(text_val.strip())
    return "\n".join(collected).strip()


def _invoke_gemini(
    genai_client: Any,
    model_name: str,
    prompt: str,
) -> str:
    """Call Gemini via Interactions API with safe fallback if needed."""
    last_error: Optional[Exception] = None
    candidate_models = [model_name]
    if model_name != "gemini-3.5-flash-lite":
        candidate_models.append("gemini-3.5-flash-lite")

    # 1. Primary path: Interactions API (google-genai >= 3.8.0)
    if hasattr(genai_client, "interactions"):
        for idx, candidate in enumerate(candidate_models):
            try:
                interaction = genai_client.interactions.create(
                    model=candidate,
                    system_instruction=SYSTEM_INSTRUCTION,
                    input=prompt,
                    generation_config={"temperature": 0.2, "max_output_tokens": 2048},
                    store=False,
                )
                status = getattr(interaction, "status", None)
                if status == "failed":
                    error_detail = getattr(interaction, "error", "Unknown interaction failure.")
                    raise LLMGenerationError(f"Gemini interaction failed: {error_detail}")
                text = _extract_interaction_text(interaction)
                if text:
                    return text
            except genai_errors.APIError as exc:
                last_error = exc
                code = getattr(exc, "code", None)
                err_lower = str(exc).lower()
                # Auth, invalid key, or quota errors won't be fixed by trying another model
                if code in (401, 403, 429) or "api key" in err_lower or "api_key" in err_lower:
                    raise LLMGenerationError(
                        f"Gemini API error ({code}): {exc}"
                    ) from exc
                if idx == 0 and len(candidate_models) > 1:
                    continue
            except LLMGenerationError:
                raise
            except Exception as exc:
                last_error = exc
                break

    # 2. Secondary fallback if Interactions endpoint is unavailable on the caller's client/tier
    if hasattr(genai_client, "models") and hasattr(genai_client.models, "generate_content"):
        for candidate in candidate_models:
            try:
                resp = genai_client.models.generate_content(
                    model=candidate,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.2,
                        max_output_tokens=2048,
                    ),
                )
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    return text
            except Exception as exc:
                last_error = exc

    if isinstance(last_error, genai_errors.APIError):
        raise LLMGenerationError(
            f"Gemini API error ({getattr(last_error, 'code', 'unknown')}): {last_error}"
        ) from last_error
    if last_error is not None:
        raise LLMGenerationError(
            f"Failed to generate answer with Gemini ({model_name}): {last_error}"
        ) from last_error
    raise LLMGenerationError(
        "Gemini returned an empty response. Please try rephrasing your question."
    )


def generate_answer(
    question: str,
    retrieved_chunks: List[RetrievedChunk],
    chat_history: Optional[List[Dict[str, str]]] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    client: Optional[genai.Client] = None,
    standalone_query: Optional[str] = None,
    context_chunks: Optional[List[RetrievedChunk]] = None,
) -> QAResponse:
    """Generate a structured, Gemini-style grounded answer from retrieved chunks."""
    resolved_model = (model_name or "").strip() or get_gemini_model()
    effective_query = standalone_query or question.strip()

    if not retrieved_chunks:
        return QAResponse(
            answer=(
                "The uploaded documents do not contain sufficient information to answer "
                "this question, or no documents have been indexed yet."
            ),
            citations=[],
            model_used=resolved_model,
            standalone_query=effective_query,
            retrieved_count=0,
        )

    genai_client = client if client is not None else create_gemini_client(api_key=api_key)
    prompt_chunks = context_chunks if context_chunks else retrieved_chunks
    context_block = format_context_for_prompt(prompt_chunks)
    history_block = format_chat_history(chat_history)

    prompt_parts = [
        "### Retrieved Document Context",
        context_block,
    ]
    if history_block:
        prompt_parts.extend(
            [
                "",
                "### Recent Conversation History (for resolving follow-up references only)",
                history_block,
                (
                    "Important: Base all factual claims strictly on the Retrieved Document "
                    "Context above, not on earlier conversation turns if those documents "
                    "are no longer present."
                ),
            ]
        )
    prompt_parts.extend(
        [
            "",
            "### User Question",
            question.strip(),
            "",
            "### Response Guidelines",
            (
                "1. Answer like an expert AI assistant (clean, direct, and well-structured, "
                "using Markdown bullet points, numbered steps, or bold categories where helpful).\n"
                "2. Synthesize and extract the actual facts, items, or explanations requested "
                "(for example, if asked for the 'tech stack', list every actual technology/tool/library "
                "found in the context—do NOT simply quote or point to a paragraph where the phrase 'tech stack' appears).\n"
                "3. Rely strictly on the Retrieved Document Context above. Do not invent external facts.\n"
                "4. Cite relevant source filenames and page numbers inline (e.g., `[document.pdf, Page 3]`).\n"
                "5. If the context genuinely does not contain the answer, clearly state that the "
                "uploaded documents do not contain sufficient information."
            ),
        ]
    )
    prompt = "\n".join(prompt_parts)

    answer_text = _invoke_gemini(
        genai_client=genai_client,
        model_name=resolved_model,
        prompt=prompt,
    )

    citations = [
        Citation(
            filename=item.chunk.filename,
            page_number=item.chunk.page_number,
            score=item.score,
            text=item.chunk.text,
            chunk_id=item.chunk.chunk_id,
        )
        for item in retrieved_chunks
    ]

    return QAResponse(
        answer=answer_text,
        citations=citations,
        model_used=resolved_model,
        standalone_query=effective_query,
        retrieved_count=len(retrieved_chunks),
    )


def answer_question(
    question: str,
    vector_store: SessionVectorStore,
    embedding_service: EmbeddingService,
    chat_history: Optional[List[Dict[str, str]]] = None,
    top_k: int = DEFAULT_TOP_K,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    client: Optional[genai.Client] = None,
) -> QAResponse:
    """Run hybrid retrieval, context expansion, and grounded Gemini answer generation."""
    retrieval_query = build_retrieval_query(question=question, chat_history=chat_history)
    query_terms = extract_query_terms(retrieval_query)
    semantic_query = expand_semantic_query(retrieval_query, query_terms)
    query_embedding = embedding_service.embed_query(semantic_query)

    retrieval_k = max(top_k, 8)
    candidate_hits = vector_store.hybrid_search(
        query_embedding=query_embedding,
        query_terms=query_terms,
        top_k=retrieval_k,
    )
    retrieved_chunks = candidate_hits[:top_k]
    context_chunks = vector_store.expand_context_chunks(
        retrieved_chunks=candidate_hits,
        neighbor_window=1,
        full_doc_threshold=80,
        max_context_chars=75_000,
    )

    return generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
        chat_history=chat_history,
        api_key=api_key,
        model_name=model_name,
        client=client,
        standalone_query=retrieval_query,
        context_chunks=context_chunks,
    )
