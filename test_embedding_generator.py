import unittest
import numpy as np

from embedding_generator import generate_embeddings


# Fake model for testing
class FakeEmbeddingModel:

    def encode(self, chunks, convert_to_numpy=True, show_progress_bar=True):

        return np.ones((len(chunks), 384), dtype=np.float32)


class TestEmbeddingGenerator(unittest.TestCase):

    def setUp(self):
        self.model = FakeEmbeddingModel()

    def test_generate_embeddings(self):
        chunks = ["Artificial Intelligence", "Machine Learning"]

        embeddings = generate_embeddings(chunks, self.model)

        self.assertEqual(embeddings.shape, (2, 384))

    def test_empty_chunks(self):
        embeddings = generate_embeddings([], self.model)

        self.assertEqual(embeddings.shape, (0, 384))

    def test_invalid_chunks_type(self):
        with self.assertRaises(TypeError):
            generate_embeddings("Hello", self.model)

    def test_non_string_chunk(self):
        with self.assertRaises(TypeError):
            generate_embeddings(["Hello", 123], self.model)

    def test_embedding_values_are_finite(self):
        chunks = ["Deep Learning"]

        embeddings = generate_embeddings(chunks, self.model)

        self.assertTrue(np.isfinite(embeddings).all())


if __name__ == "__main__":
    unittest.main()