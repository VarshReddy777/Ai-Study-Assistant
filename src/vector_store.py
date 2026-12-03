"""In-memory vector store with FAISS acceleration and a NumPy fallback.

Embeddings are L2-normalised on insertion, so inner product equals cosine
similarity. Each indexed document gets its own :class:`VectorStore`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from src.exceptions import VectorStoreError
from src.text_chunker import Chunk

try:  # FAISS is optional at import time; the NumPy backend covers its absence.
    import faiss  # type: ignore

    FAISS_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    faiss = None  # type: ignore
    FAISS_AVAILABLE = False


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its cosine similarity to the query."""

    chunk: Chunk
    score: float


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return np.ascontiguousarray(matrix / norms, dtype=np.float32)


class VectorStore:
    """Stores chunk embeddings and answers top-k similarity queries."""

    def __init__(self, dimension: int, use_faiss: Optional[bool] = None) -> None:
        if dimension <= 0:
            raise VectorStoreError("dimension must be a positive integer.")
        if use_faiss and not FAISS_AVAILABLE:
            raise VectorStoreError("FAISS was requested but 'faiss-cpu' is not installed.")
        self.dimension = dimension
        self._use_faiss = FAISS_AVAILABLE if use_faiss is None else bool(use_faiss)
        self._chunks: List[Chunk] = []
        self._matrix = np.empty((0, dimension), dtype=np.float32)
        self._index = faiss.IndexFlatIP(dimension) if self._use_faiss else None

    @property
    def backend(self) -> str:
        return "faiss" if self._use_faiss else "numpy"

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------ API
    def add(self, chunks: Sequence[Chunk], embeddings: np.ndarray) -> None:
        """Index ``chunks`` with their ``embeddings`` (one row per chunk)."""
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2:
            raise VectorStoreError("embeddings must be a 2-D array.")
        if vectors.shape[0] != len(chunks):
            raise VectorStoreError(
                f"Got {len(chunks)} chunks but {vectors.shape[0]} embedding rows."
            )
        if vectors.shape[0] == 0:
            return
        if vectors.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Embedding dimension {vectors.shape[1]} does not match store dimension {self.dimension}."
            )
        if not np.isfinite(vectors).all():
            raise VectorStoreError("embeddings contain NaN or infinite values.")

        vectors = _normalize(vectors)
        if self._index is not None:
            self._index.add(vectors)
        else:
            self._matrix = np.vstack([self._matrix, vectors])
        self._chunks.extend(chunks)

    def search(
        self, query_embedding: np.ndarray, top_k: int = 4, min_score: Optional[float] = None
    ) -> List[SearchResult]:
        """Return up to ``top_k`` most similar chunks, best first."""
        if top_k < 1:
            raise VectorStoreError("top_k must be at least 1.")
        if not self._chunks:
            return []

        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise VectorStoreError(
                f"Query dimension {query.shape[1]} does not match store dimension {self.dimension}."
            )
        query = _normalize(query)
        k = min(top_k, len(self._chunks))

        if self._index is not None:
            scores, ids = self._index.search(query, k)
            pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
        else:
            all_scores = self._matrix @ query[0]
            top = np.argsort(-all_scores)[:k]
            pairs = [(int(i), float(all_scores[i])) for i in top]

        results = [SearchResult(chunk=self._chunks[i], score=s) for i, s in pairs]
        if min_score is not None:
            results = [r for r in results if r.score >= min_score]
        return results
