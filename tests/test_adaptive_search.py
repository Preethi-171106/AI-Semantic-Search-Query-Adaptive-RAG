import unittest
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from modules.bm25_search import create_bm25_index
from modules.semantic_search import create_faiss_index
from modules.query_analyzer import compute_bm25_faiss_agreement, analyze_query_characteristics
from modules.adaptive_search import (
    evaluate_adaptive_decision,
    adaptive_search,
    DEFAULT_AGREEMENT_THRESHOLD,
    DEFAULT_BM25_STRENGTH_THRESHOLD
)


class TestAdaptiveSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample_chunks = [
            "Python lambda function is an anonymous inline function defined with the lambda keyword.",
            "FAISS library provides fast dense vector similarity search and clustering.",
            "BM25 is a ranking function used in information retrieval based on TF-IDF weighting.",
            "Exception handling in Python utilizes try, except, finally blocks to manage runtime errors.",
            "TCP reliable transmission protocol manages packet sequencing, acknowledgments, and flow control.",
            "A dictionary in Python is an unordered mutable mapping of key-value pairs.",
            "Linear regression is a supervised machine learning algorithm for continuous target prediction."
        ]
        cls.model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = cls.model.encode(cls.sample_chunks)
        cls.faiss_index = create_faiss_index(embeddings)
        cls.bm25_index = create_bm25_index(cls.sample_chunks)

    # 1. Test BM25/FAISS Agreement Calculation
    def test_agreement_calculation_overlap(self):
        bm25_top = [0, 1, 2, 3, 4]
        faiss_top = [0, 1, 2, 5, 6]
        # Overlap is {0, 1, 2} (3 items) / 5 = 0.60
        ag = compute_bm25_faiss_agreement(bm25_top, faiss_top, n=5)
        self.assertAlmostEqual(ag, 0.60, places=2)

    def test_agreement_calculation_zero_and_empty(self):
        ag_zero = compute_bm25_faiss_agreement([0, 1], [2, 3], n=2)
        self.assertAlmostEqual(ag_zero, 0.0, places=2)

        ag_empty = compute_bm25_faiss_agreement([], [], n=5)
        self.assertEqual(ag_empty, 0.0)

    # 2. Test Query Feature Extraction
    def test_query_feature_extraction(self):
        q = "What is a lambda function in python?"
        feats = analyze_query_characteristics(
            query=q,
            bm25_top_scores=[0.85, 0.4, 0.2],
            faiss_top_scores=[0.75, 0.5, 0.3],
            agreement_score=0.6
        )
        self.assertTrue(feats["is_question"])
        self.assertIn("lambda", feats["technical_terms"])
        self.assertIn("function", feats["technical_terms"])
        self.assertGreater(feats["technical_term_density"], 0.2)
        self.assertAlmostEqual(feats["bm25_top_score"], 0.85, places=2)
        self.assertEqual(feats["inferred_query_type"], "Mixed")

    # 3. Test Exact Keyword Feature Extraction
    def test_exact_keyword_query_analysis(self):
        q = "lambda def function"
        feats = analyze_query_characteristics(
            query=q,
            bm25_top_scores=[0.9, 0.4],
            faiss_top_scores=[0.8, 0.3],
            agreement_score=0.8
        )
        self.assertFalse(feats["is_question"])
        self.assertEqual(feats["inferred_query_type"], "Exact Keyword")

    # 4. Test Empty Query Feature Extraction
    def test_empty_query_analysis(self):
        feats = analyze_query_characteristics("")
        self.assertEqual(feats["token_count"], 0)
        self.assertEqual(feats["inferred_query_type"], "Empty")

    # 5. Test Decision Logic (High Agreement -> Hybrid Only)
    def test_decision_logic_high_agreement(self):
        feats = {
            "bm25_top_score": 0.85,
            "technical_term_density": 0.4,
            "inferred_query_type": "Exact Keyword"
        }
        rerank_used, reason = evaluate_adaptive_decision(
            agreement_score=0.70,
            query_features=feats,
            agreement_threshold=0.40
        )
        self.assertFalse(rerank_used)
        self.assertIn("High BM25/FAISS agreement", reason)

    # 6. Test Decision Logic (Low Agreement -> Rerank)
    def test_decision_logic_low_agreement(self):
        feats = {
            "bm25_top_score": 0.25,
            "technical_term_density": 0.1,
            "inferred_query_type": "Challenging"
        }
        rerank_used, reason = evaluate_adaptive_decision(
            agreement_score=0.20,
            query_features=feats,
            agreement_threshold=0.40
        )
        self.assertTrue(rerank_used)
        self.assertIn("Low BM25/FAISS agreement", reason)

    # 7. Test Adaptive Search Execution (Hybrid Only Path)
    def test_adaptive_search_hybrid_path(self):
        q = "lambda function"
        out = adaptive_search(
            chunks=self.sample_chunks,
            query=q,
            model=self.model,
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            alpha=0.4,
            top_k=3,
            agreement_threshold=0.10,  # Low threshold forces agreement >= threshold -> Hybrid only
            agreement_n=3
        )
        self.assertIn("results", out)
        self.assertEqual(len(out["results"]), 3)
        self.assertFalse(out["reranking_used"])
        self.assertIn("Hybrid only", out["search_mode"])
        self.assertIsNone(out["results"][0]["reranker_score"])
        self.assertEqual(out["results"][0]["final_rank"], 1)

    # 8. Test Adaptive Search Execution (Reranker Path)
    def test_adaptive_search_reranker_path(self):
        q = "explain reliable packet transmission across networks"
        out = adaptive_search(
            chunks=self.sample_chunks,
            query=q,
            model=self.model,
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            alpha=0.4,
            candidate_k=5,
            top_k=2,
            agreement_threshold=0.99,  # High threshold forces reranking
            agreement_n=3
        )
        self.assertIn("results", out)
        self.assertEqual(len(out["results"]), 2)
        self.assertTrue(out["reranking_used"])
        self.assertIn("Reranker", out["search_mode"])
        self.assertIsNotNone(out["results"][0]["reranker_score"])

    # 9. Test Empty Query / Empty Chunks Handling
    def test_empty_query_and_empty_chunks(self):
        out_q = adaptive_search(self.sample_chunks, "", self.model, self.faiss_index, self.bm25_index)
        self.assertEqual(len(out_q["results"]), 0)
        self.assertFalse(out_q["reranking_used"])

        out_c = adaptive_search([], "python", self.model, self.faiss_index, self.bm25_index)
        self.assertEqual(len(out_c["results"]), 0)

    # 10. Test Ground-Truth Independence (No Labels Leaked)
    def test_no_ground_truth_leakage(self):
        import inspect
        sig = inspect.signature(adaptive_search)
        self.assertNotIn("relevant_chunks", sig.parameters)
        self.assertNotIn("ground_truth", sig.parameters)

    # 11. Test Latency and Metadata Correctness
    def test_metadata_and_latency_fields(self):
        out = adaptive_search(
            chunks=self.sample_chunks,
            query="Python dictionaries",
            model=self.model,
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            alpha=0.4,
            top_k=2
        )
        self.assertIn("latency_ms", out)
        self.assertIn("total_ms", out["latency_ms"])
        self.assertIn("retrieval_ms", out["latency_ms"])
        self.assertIn("query_features", out)
        self.assertIn("decision_reason", out)
        self.assertIsInstance(out["reranking_used"], bool)


if __name__ == "__main__":
    unittest.main()
