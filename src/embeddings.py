"""Embedding generation for document chunks and user questions.

Two backends are available:

``sentence-transformers`` (default, used in production)
    Pretrained Hugging Face model (``all-MiniLM-L6-v2``) producing true semantic
    embeddings. The model is downloaded on first use.

``hashing``
    A small, dependency-free *lexical* embedding based on feature hashing of
    word unigrams and bigrams. It does not understand synonyms, so it is meant
    for offline use, quick demos and automated tests, not for production quality.

The same :class:`EmbeddingModel` instance must embed both documents and queries
so they live in the same vector space; the RAG pipeline guarantees this.
"""
from __future__ import annotations

import math
import re
import zlib
from collections import Counter
from typing import Any, List, Optional, Sequence

import numpy as np

from src.config import DEFAULT_EMBEDDING_MODEL, SUPPORTED_EMBEDDING_BACKENDS
from src.exceptions import EmbeddingError

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be been but by can do does for from had has have how i if in into is it "
    "its of on or that the their then there these they this to was were what when where which "
    "who whom why will with would you your".split()
)
_SUFFIXES = ("ing", "ed", "es", "s")


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


def _stem(token: str) -> str:
    """Very light suffix stripping so 'chunks'/'chunking' match 'chunk'."""
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


class EmbeddingModel:
    """Turns text into L2-normalised ``float32`` vectors."""

    def __init__(
        self,
        backend: str = "sentence-transformers",
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        hashing_dimension: int = 1024,
    ) -> None:
        if backend not in SUPPORTED_EMBEDDING_BACKENDS:
            raise EmbeddingError(
                f"Unknown embedding backend {backend!r}. Choose from {SUPPORTED_EMBEDDING_BACKENDS}."
            )
        if hashing_dimension < 16:
            raise EmbeddingError("hashing_dimension must be at least 16.")
        self.backend = backend
        self.model_name = model_name
        self._hashing_dimension = hashing_dimension
        self._model: Optional[Any] = None
        if backend == "sentence-transformers":
            self._model = self._load_sentence_transformer(model_name)
            dimension = self._model.get_sentence_embedding_dimension()
            self.dimension = int(dimension)
        else:
            self.dimension = hashing_dimension

    # ------------------------------------------------------------------ API
    def embed_documents(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Embed many texts; returns an array of shape ``(len(texts), dimension)``."""
        if len(texts) == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        try:
            if self._model is not None:
                vectors = self._model.encode(
                    list(texts),
                    batch_size=batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return _l2_normalize(np.asarray(vectors, dtype=np.float32))
            return _l2_normalize(np.vstack([self._hash_embed(t) for t in texts]))
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one question; returns a vector of shape ``(dimension,)``."""
        return self.embed_documents([query])[0]

    # ------------------------------------------------------------- internals
    @staticmethod
    def _load_sentence_transformer(model_name: str) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "The 'sentence-transformers' package is not installed. "
                "Run: pip install -r requirements.txt  "
                "(or set EMBEDDING_BACKEND=hashing for the offline lexical fallback)."
            ) from exc
        try:
            return SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"Could not load embedding model '{model_name}': {exc}. "
                "The first run needs an internet connection to download the model."
            ) from exc

    def _hash_embed(self, text: str) -> np.ndarray:
        tokens = [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]
        features: List[str] = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        vector = np.zeros(self._hashing_dimension, dtype=np.float32)
        for feature, count in Counter(features).items():
            slot = zlib.crc32(feature.encode("utf-8")) % self._hashing_dimension
            vector[slot] += 1.0 + math.log(count)
        return vector
