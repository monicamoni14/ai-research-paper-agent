
import unittest
import chromadb
import numpy as np

from vector_database import (
    get_collection,
    store_chunks,
    search_chunks
)


class TestVectorDatabase(unittest.TestCase):

    def setUp(self):
        # Create a temporary in-memory database
        self.client = chromadb.EphemeralClient()

        self.collection = get_collection(
            self.client,
            "test_research_papers"
        )

    def test_get_collection(self):
        self.assertEqual(
            self.collection.name,
            "test_research_papers"
        )

    def test_store_chunks(self):

        chunks = [
            "The Transformer uses an attention mechanism.",
            "The model was trained using the Adam optimizer."
        ]

        embeddings = np.array([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ], dtype=np.float32)

        count = store_chunks(
            self.collection,
            chunks,
            embeddings,
            "test_paper.pdf"
        )

        self.assertEqual(count, 2)
        self.assertEqual(self.collection.count(), 2)

    def test_search_chunks(self):

        chunks = [
            "The Transformer uses an attention mechanism.",
            "The model was trained using the Adam optimizer."
        ]

        embeddings = np.array([
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6]
        ], dtype=np.float32)

        store_chunks(
            self.collection,
            chunks,
            embeddings,
            "test_paper.pdf"
        )

        query_embedding = np.array(
            [0.4, 0.5, 0.6],
            dtype=np.float32
        )

        results = search_chunks(
            self.collection,
            query_embedding,
            n_results=1
        )

        self.assertEqual(
            len(results["documents"][0]),
            1
        )

        self.assertEqual(
            results["documents"][0][0],
            "The model was trained using the Adam optimizer."
        )

    def test_duplicate_upsert(self):

        chunks = [
            "The Transformer uses attention."
        ]

        embeddings = np.array([
            [0.1, 0.2, 0.3]
        ], dtype=np.float32)

        store_chunks(
            self.collection,
            chunks,
            embeddings,
            "test_paper.pdf"
        )

        store_chunks(
            self.collection,
            chunks,
            embeddings,
            "test_paper.pdf"
        )

        self.assertEqual(
            self.collection.count(),
            1
        )


if __name__ == "__main__":
    unittest.main()
