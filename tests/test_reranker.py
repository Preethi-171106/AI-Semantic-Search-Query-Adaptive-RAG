import os
import sys
import unittest
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.bm25_search import create_bm25_index
from modules.semantic_search import create_faiss_index
from modules.hybrid_search import hybrid_search
from modules.reranker import load_reranker, rerank_results
from evaluation.reranker_experiment import (
    run_candidate_k_sweep,
    evaluate_reranked_system,
    compute_statistical_significance
)


class TestCrossEncoderReranker(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.chunks = [
            "Python list comprehensions provide a concise way to create lists using expressions and loops.",
            "Dictionaries store key-value pairs where keys must be immutable types like strings or numbers.",
            "Handling exceptions in Python is accomplished using try and except blocks to catch errors.",
            "Object-oriented programming in Python supports classes, instances, and multiple inheritance.",
            "The json module provides serialization and deserialization functions like dumps and loads."
        ]
        cls.model = SentenceTransformer("all-MiniLM-L6-v2")
        cls.embeddings = cls.model.encode(cls.chunks)
        cls.faiss_index = create_faiss_index(cls.embeddings)
        cls.bm25_index = create_bm25_index(cls.chunks)
        cls.reranker_model = load_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")

        cls.sample_dataset = [
            {
                "query_id": "T01",
                "query": "How to write list comprehensions in Python?",
                "category": "Exact Keyword",
                "difficulty": "Easy",
                "relevant_chunks": [0]
            },
            {
                "query_id": "T02",
                "query": "Key-value pair data structures with immutable keys",
                "category": "Semantic",
                "difficulty": "Medium",
                "relevant_chunks": [1]
            }
        ]

    def test_reranker_loading(self):
        """Test 1: Cross-Encoder model loads properly."""
        self.assertIsNotNone(self.reranker_model)
        self.assertIsInstance(self.reranker_model, CrossEncoder)

    def test_candidate_generation_and_scoring(self):
        """Test 2 & 3: Candidate pool generation and score computation."""
        query = "How to write list comprehensions?"
        candidates = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.4, top_k=4
        )
        self.assertEqual(len(candidates), 4)

        reranked = rerank_results(
            query=query,
            candidates=candidates,
            reranker_model=self.reranker_model,
            top_k=3
        )
        self.assertEqual(len(reranked), 3)

        for res in reranked:
            self.assertIn("reranker_score", res)
            self.assertIsInstance(res["reranker_score"], float)

    def test_sorting_and_top_k(self):
        """Test 4 & 5: Results are strictly sorted by reranker_score descending and top_k is respected."""
        query = "Python exception handling try except"
        candidates = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.4, top_k=5
        )
        reranked = rerank_results(
            query=query,
            candidates=candidates,
            reranker_model=self.reranker_model,
            top_k=2
        )
        self.assertEqual(len(reranked), 2)
        self.assertGreaterEqual(reranked[0]["reranker_score"], reranked[1]["reranker_score"])
        self.assertEqual(reranked[0]["final_rank"], 1)
        self.assertEqual(reranked[1]["final_rank"], 2)

    def test_original_scores_preserved(self):
        """Test 6: Original hybrid, bm25, semantic scores and initial ranks are preserved."""
        query = "classes inheritance"
        candidates = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.4, top_k=3
        )
        reranked = rerank_results(
            query=query,
            candidates=candidates,
            reranker_model=self.reranker_model,
            top_k=3
        )
        for item in reranked:
            self.assertIn("bm25_score", item)
            self.assertIn("semantic_score", item)
            self.assertIn("hybrid_score", item)
            self.assertIn("initial_hybrid_rank", item)
            self.assertIn("final_rank", item)

    def test_candidate_k_experiment(self):
        """Test 7: Candidate-K sweep executes across different pool sizes."""
        sweep_res = run_candidate_k_sweep(
            chunks=self.chunks,
            dataset=self.sample_dataset,
            model=self.model,
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            reranker_model=self.reranker_model,
            candidate_k_values=[2, 3, 5],
            alpha=0.4,
            final_k=2
        )
        self.assertEqual(len(sweep_res["results"]), 3)
        self.assertIn("best_candidate_k", sweep_res)
        self.assertIn(sweep_res["best_candidate_k"], [2, 3, 5])

    def test_statistical_significance_calculation(self):
        """Test 8: Statistical significance test returns valid structure and p-value."""
        # Case 1: identical arrays -> p = 1.0, not significant
        res_ident = compute_statistical_significance([1.0, 0.5], [1.0, 0.5])
        self.assertFalse(res_ident["is_significant"])
        self.assertEqual(res_ident["p_value"], 1.0)

        # Case 2: different arrays
        res_diff = compute_statistical_significance([0.5, 0.25, 0.33, 0.5, 0.2], [1.0, 1.0, 1.0, 1.0, 1.0])
        self.assertIn("p_value", res_diff)
        self.assertIn("is_significant", res_diff)

    def test_no_duplicate_chunks(self):
        """Test 9: Reranked list contains unique chunk IDs."""
        query = "json serialization"
        candidates = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.4, top_k=5
        )
        reranked = rerank_results(query, candidates, self.reranker_model, top_k=5)
        chunk_ids = [r["chunk_id"] for r in reranked]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))

    def test_edge_cases_and_fallbacks(self):
        """Test 10: Empty candidate list, empty query, or None handled safely."""
        self.assertEqual(rerank_results("", [{"text": "abc"}], self.reranker_model), [])
        self.assertEqual(rerank_results("test query", [], self.reranker_model), [])


if __name__ == "__main__":
    unittest.main()
