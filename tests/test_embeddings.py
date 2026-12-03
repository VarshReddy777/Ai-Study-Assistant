"""Tests for src/embeddings.py (hashing backend runs fully offline)."""
import importlib.util
import unittest

import numpy as np

from src.embeddings import EmbeddingModel
from src.exceptions import EmbeddingError


class HashingEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.model = EmbeddingModel(backend="hashing")

    def test_shape_dtype_and_normalisation(self):
        vectors = self.model.embed_documents(["alpha beta gamma", "delta epsilon", "zeta"])
        self.assertEqual(vectors.shape, (3, self.model.dimension))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    def test_deterministic_across_instances(self):
        other = EmbeddingModel(backend="hashing")
        a = self.model.embed_query("chunk overlap preserves context")
        b = other.embed_query("chunk overlap preserves context")
        np.testing.assert_array_equal(a, b)

    def test_query_and_document_share_the_same_space(self):
        doc = self.model.embed_documents(["chunk overlap preserves context"])[0]
        query = self.model.embed_query("chunk overlap preserves context")
        self.assertAlmostEqual(float(doc @ query), 1.0, places=5)

    def test_related_text_scores_higher_than_unrelated(self):
        docs = self.model.embed_documents(
            ["Cosine similarity compares embedding vectors.", "Bananas are yellow tropical fruit."]
        )
        query = self.model.embed_query("How is cosine similarity computed for embeddings?")
        self.assertGreater(float(docs[0] @ query), float(docs[1] @ query))

    def test_empty_list_returns_empty_matrix(self):
        self.assertEqual(self.model.embed_documents([]).shape, (0, self.model.dimension))

    def test_text_without_tokens_gives_zero_vector_without_crashing(self):
        vector = self.model.embed_query("!!! ???")
        self.assertEqual(vector.shape, (self.model.dimension,))
        self.assertTrue(np.isfinite(vector).all())

    def test_unknown_backend_raises(self):
        with self.assertRaises(EmbeddingError):
            EmbeddingModel(backend="does-not-exist")


@unittest.skipIf(importlib.util.find_spec("sentence_transformers") is not None, "sentence-transformers is installed")
class MissingSentenceTransformersTests(unittest.TestCase):
    def test_clear_error_when_package_missing(self):
        with self.assertRaises(EmbeddingError) as ctx:
            EmbeddingModel(backend="sentence-transformers")
        self.assertIn("sentence-transformers", str(ctx.exception))


@unittest.skipIf(importlib.util.find_spec("sentence_transformers") is None, "sentence-transformers not installed")
class SentenceTransformerBackendTests(unittest.TestCase):
    """Runs only on machines with sentence-transformers and a cached/downloadable model."""

    def test_semantic_similarity(self):
        model = EmbeddingModel()
        docs = model.embed_documents(["A feline sat on the mat.", "Stock markets fell sharply."])
        query = model.embed_query("A cat is resting on a rug.")
        self.assertGreater(float(docs[0] @ query), float(docs[1] @ query))
        self.assertEqual(docs.shape[1], model.dimension)


if __name__ == "__main__":
    unittest.main()
