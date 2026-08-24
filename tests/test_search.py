import sys
import os
import unittest
import numpy as np
from sentence_transformers import SentenceTransformer

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.bm25_search import tokenize_text, create_bm25_index, bm25_search, get_bm25_scores
from modules.semantic_search import create_faiss_index, semantic_search, get_semantic_all_scores
from modules.hybrid_search import min_max_normalize, hybrid_search, get_search_breakdown
from evaluation.evaluate import precision_at_k, recall_at_k, mean_reciprocal_rank, run_benchmark_evaluation


class TestHybridSearch(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.chunks = [
            "Transmission Control Protocol (TCP) is a connection-oriented protocol providing reliable byte stream delivery.",
            "User Datagram Protocol (UDP) is a connectionless, lightweight protocol used for fast gaming and live video streaming.",
            "Reliable communication between two host computers is achieved by establishing an end-to-end virtual circuit.",
            "Python is an interpreted, high-level programming language supporting object-oriented and functional paradigms.",
            "TCP three-way handshake establishes a synchronized TCP connection using SYN, SYN-ACK, and ACK packets."
        ]
        cls.model = SentenceTransformer("all-MiniLM-L6-v2")
        cls.embeddings = cls.model.encode(cls.chunks)
        cls.faiss_index = create_faiss_index(cls.embeddings)
        cls.bm25_index = create_bm25_index(cls.chunks)

    def test_bm25_exact_keyword(self):
        """Test 1: Exact keyword query 'TCP' should rank TCP chunks at top."""
        query = "What is TCP?"
        indices, scores = bm25_search(self.chunks, query, top_k=3, bm25_index=self.bm25_index)
        self.assertGreater(len(indices), 0)
        self.assertIn(indices[0], [0, 4])
        self.assertGreater(scores[0], 0.0)

    def test_semantic_conceptual_query(self):
        """Test 2: Semantic query without exact keyword 'TCP' should retrieve conceptual match."""
        query = "How does reliable communication happen between two computers?"
        indices, distances, similarities = semantic_search(self.model, self.faiss_index, self.chunks, query, top_k=3)
        self.assertGreater(len(indices), 0)
        self.assertIn(indices[0], [2, 0])

    def test_hybrid_mixed_query(self):
        """Test 3: Mixed query with both keyword and semantic concepts."""
        query = "Explain TCP three way handshake process"
        results = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.6, top_k=3
        )
        self.assertGreater(len(results), 0)
        self.assertEqual(results[0]["chunk_id"], 4)
        self.assertIn("hybrid_score", results[0])
        self.assertIn("semantic_score", results[0])
        self.assertIn("bm25_score", results[0])

    def test_irrelevant_query(self):
        """Test 4: Irrelevant query has zero keyword match."""
        query = "Ancient Egyptian pyramids architecture"
        scores = get_bm25_scores(self.bm25_index, query)
        self.assertEqual(np.sum(scores), 0.0)

    def test_alpha_extremes(self):
        """Test hybrid behavior when alpha=0.0 (pure BM25) and alpha=1.0 (pure Semantic)."""
        query = "TCP packet"
        res_bm25_only = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.0, top_k=3
        )
        res_semantic_only = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=1.0, top_k=3
        )
        self.assertAlmostEqual(res_bm25_only[0]["hybrid_score"], res_bm25_only[0]["bm25_score"], places=4)
        self.assertAlmostEqual(res_semantic_only[0]["hybrid_score"], res_semantic_only[0]["semantic_score"], places=4)

    def test_evaluation_metrics(self):
        """Test precision, recall, and MRR calculations."""
        retrieved = [0, 4, 1]
        relevant = [0, 2]
        p = precision_at_k(retrieved, relevant, k=2)
        r = recall_at_k(retrieved, relevant, k=2)
        mrr = mean_reciprocal_rank(retrieved, relevant)

        self.assertEqual(p, 0.5)
        self.assertEqual(r, 0.5)
        self.assertEqual(mrr, 1.0)

    def test_search_breakdown(self):
        """Test generation of ablation comparison tables."""
        query = "TCP protocol"
        breakdown = get_search_breakdown(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.6, top_k=3
        )
        self.assertEqual(len(breakdown["bm25"]), 3)
        self.assertEqual(len(breakdown["semantic"]), 3)
        self.assertEqual(len(breakdown["hybrid"]), 3)


if __name__ == "__main__":
    unittest.main()
