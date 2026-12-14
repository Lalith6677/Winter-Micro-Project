"""Embedding generation using sentence-transformers (all-MiniLM-L6-v2)."""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"


class EmbeddingModelError(RuntimeError):
    """Raised when the embedding model fails to load or generate valid vectors."""


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model once per process.

    Args:
        model_name: HuggingFace / sentence-transformers model identifier.

    Returns:
        Loaded SentenceTransformer instance.

    Raises:
        EmbeddingModelError: If the model cannot be loaded.
    """
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise EmbeddingModelError(
            f"Failed to load embedding model '{model_name}': {exc}"
        ) from exc


class EmbeddingService:
    """Generates consistent float32 vector embeddings for document chunks and queries."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = load_embedding_model(model_name)
        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            getattr(self._model, "get_sentence_embedding_dimension", None),
        )
        dim = get_dim() if callable(get_dim) else None
        if not isinstance(dim, int) or dim <= 0:
            raise EmbeddingModelError(
                f"Invalid embedding dimension ({dim}) for model '{model_name}'."
            )
        self.dimension: int = dim

    def embed_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> np.ndarray:
        """Convert a sequence of text chunks into a 2D float32 numpy array.

        Args:
            texts: Non-empty sequence of strings to encode.
            batch_size: Encoding batch size for throughput.
            normalize: Whether to L2-normalize vectors for cosine similarity via inner product.

        Returns:
            NumPy array of shape `(len(texts), self.dimension)` with dtype `float32`.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        try:
            vectors = self._model.encode(
                list(texts),
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
            )
        except Exception as exc:
            raise EmbeddingModelError(f"Failed to generate embeddings: {exc}") from exc

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.shape != (len(texts), self.dimension):
            raise EmbeddingModelError(
                f"Embedding shape mismatch: expected ({len(texts)}, {self.dimension}), "
                f"got {arr.shape}."
            )
        return np.ascontiguousarray(arr, dtype=np.float32)

    def embed_query(self, query: str, normalize: bool = True) -> np.ndarray:
        """Convert a user question string into a 2D `(1, dimension)` float32 embedding."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty.")
        return self.embed_texts([cleaned], batch_size=1, normalize=normalize)
