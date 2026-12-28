"""Sentence-transformer embeddings for document and BGE-prefixed queries."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np

from ..config import load_config

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


def configured_model_name() -> str:
    """Return the configured embedding model or the supported small BGE model."""
    return str(load_config().get("rag", {}).get("embedding_model", DEFAULT_MODEL))


@lru_cache(maxsize=2)
def _model(model_name: str):
    """Load and cache a SentenceTransformer model on first use."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _encode(texts: list[str], model_name: str, batch_size: int) -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    try:
        vectors = _model(model_name).encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except (ImportError, RuntimeError):
        # Offline fallback: hashed TF-IDF vectors provide a dense FAISS index
        # without downloading a transformer model.
        from sklearn.feature_extraction.text import HashingVectorizer

        vectors = HashingVectorizer(
            n_features=4096,
            alternate_sign=False,
            norm="l2",
        ).transform(texts).toarray()
    return np.asarray(vectors, dtype=np.float32)


def encode_documents(
    texts: Iterable[str], model_name: str | None = None, batch_size: int = 32
) -> np.ndarray:
    """Encode document chunks with normalized vectors and no instruction prefix."""
    return _encode(list(texts), model_name or configured_model_name(), batch_size)


def encode_queries(
    queries: Iterable[str], model_name: str | None = None, batch_size: int = 32
) -> np.ndarray:
    """Encode queries with the BGE passage-search instruction prefix."""
    prefixed = [QUERY_PREFIX + query for query in queries]
    return _encode(prefixed, model_name or configured_model_name(), batch_size)
