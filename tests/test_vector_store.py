"""Tests for src/vector_store.py. FAISS-specific tests run only if faiss-cpu is installed."""
import unittest

import numpy as np

from src.exceptions import VectorStoreError
from src.text_chunker import Chunk
from src.vector_store import FAISS_AVAILABLE, VectorStore


def make_chunks(n):
    return [Chunk(f"doc#p{i + 1}-c{i}", f"text {i}", "doc.pdf", i + 1, i) for i in range(n)]


def axis_vectors(n, dim=8):
    return np.eye(dim, dtype=np.float32)[:n]


class VectorStoreTests(unittest.TestCase):
    def make_store(self):
        store = VectorStore(dimension=8, use_faiss=False)
        store.add(make_chunks(4), axis_vectors(4))
        return store

    def test_returns_best_match_first_with_metadata(self):
        store = self.make_store()
        query = np.array([0, 0.2, 1, 0, 0, 0, 0, 0], dtype=np.float32)
        results = store.search(query, top_k=2)
        self.assertEqual(results[0].chunk.page, 3)
        self.assertEqual(results[1].chunk.page, 2)
        self.assertGreater(results[0].score, results[1].score)
        self.assertEqual(results[0].chunk.document, "doc.pdf")

    def test_top_k_larger_than_store_returns_everything(self):
        self.assertEqual(len(self.make_store().search(np.ones(8, dtype=np.float32), top_k=50)), 4)

    def test_min_score_filters_weak_matches(self):
        store = self.make_store()
        query = axis_vectors(1)[0]
        results = store.search(query, top_k=4, min_score=0.5)
        self.assertEqual([r.chunk.page for r in results], [1])

    def test_empty_store_returns_empty_list(self):
        self.assertEqual(VectorStore(8, use_faiss=False).search(np.ones(8, dtype=np.float32)), [])

    def test_adding_in_batches_accumulates(self):
        store = VectorStore(8, use_faiss=False)
        store.add(make_chunks(2), axis_vectors(2))
        store.add(make_chunks(3)[2:], axis_vectors(3)[2:])
        self.assertEqual(len(store), 3)

    def test_dimension_mismatch_is_rejected(self):
        store = VectorStore(8, use_faiss=False)
        with self.assertRaises(VectorStoreError):
            store.add(make_chunks(1), np.ones((1, 5), dtype=np.float32))
        with self.assertRaises(VectorStoreError):
            self.make_store().search(np.ones(5, dtype=np.float32))

    def test_chunk_embedding_count_mismatch_is_rejected(self):
        with self.assertRaises(VectorStoreError):
            VectorStore(8, use_faiss=False).add(make_chunks(3), axis_vectors(2))

    def test_nan_embeddings_are_rejected(self):
        bad = axis_vectors(1)
        bad[0, 0] = np.nan
        with self.assertRaises(VectorStoreError):
            VectorStore(8, use_faiss=False).add(make_chunks(1), bad)

    def test_invalid_top_k_and_dimension(self):
        with self.assertRaises(VectorStoreError):
            self.make_store().search(np.ones(8, dtype=np.float32), top_k=0)
        with self.assertRaises(VectorStoreError):
            VectorStore(0)

    def test_backend_name(self):
        self.assertEqual(VectorStore(8, use_faiss=False).backend, "numpy")


@unittest.skipIf(FAISS_AVAILABLE, "faiss is installed")
class FaissMissingTests(unittest.TestCase):
    def test_requesting_faiss_without_package_raises(self):
        with self.assertRaises(VectorStoreError):
            VectorStore(8, use_faiss=True)

    def test_auto_mode_falls_back_to_numpy(self):
        self.assertEqual(VectorStore(8).backend, "numpy")


@unittest.skipUnless(FAISS_AVAILABLE, "faiss-cpu not installed")
class FaissBackendTests(unittest.TestCase):
    """Runs only where faiss-cpu is installed; checks parity with the NumPy backend."""

    def test_faiss_and_numpy_return_the_same_ranking(self):
        rng = np.random.default_rng(0)
        vectors = rng.normal(size=(20, 8)).astype(np.float32)
        query = rng.normal(size=8).astype(np.float32)
        stores = {}
        for flag in (True, False):
            store = VectorStore(8, use_faiss=flag)
            store.add(make_chunks(20), vectors)
            stores[flag] = store.search(query, top_k=5)
        self.assertEqual(stores[True][0].chunk.chunk_id, stores[False][0].chunk.chunk_id)
        self.assertEqual(
            [r.chunk.chunk_id for r in stores[True]], [r.chunk.chunk_id for r in stores[False]]
        )
        self.assertEqual(VectorStore(8, use_faiss=True).backend, "faiss")


if __name__ == "__main__":
    unittest.main()
