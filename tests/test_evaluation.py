import os
import sys
import unittest
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.bm25_search import create_bm25_index
from modules.semantic_search import create_faiss_index
from evaluation.build_dataset import load_dataset, save_dataset, VALID_CATEGORIES, VALID_DIFFICULTIES
from evaluation.evaluate import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    evaluate_retrieval_system,
    evaluate_categories
)
from evaluation.alpha_experiment import run_alpha_sweep, format_alpha_results_table
from evaluation.visualize_results import generate_all_visualizations


class TestEvaluationFramework(unittest.TestCase):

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
            },
            {
                "query_id": "T03",
                "query": "Catching exceptions with try except clauses",
                "category": "Mixed",
                "difficulty": "Easy",
                "relevant_chunks": [2]
            }
        ]

    def test_precision_at_k_calculation(self):
        """Test Precision@K formula with various scenarios."""
        retrieved = [0, 1, 2, 3, 4]
        relevant = [0, 2]

        # Precision@1: [0] -> 1/1 = 1.0
        self.assertEqual(precision_at_k(retrieved, relevant, k=1), 1.0)
        # Precision@2: [0, 1] -> 1/2 = 0.5
        self.assertEqual(precision_at_k(retrieved, relevant, k=2), 0.5)
        # Precision@4: [0, 1, 2, 3] -> 2/4 = 0.5
        self.assertEqual(precision_at_k(retrieved, relevant, k=4), 0.5)
        # Edge cases: k=0, empty lists
        self.assertEqual(precision_at_k([], relevant, k=5), 0.0)
        self.assertEqual(precision_at_k(retrieved, [], k=5), 0.0)
        self.assertEqual(precision_at_k(retrieved, relevant, k=0), 0.0)

    def test_recall_at_k_calculation(self):
        """Test Recall@K formula with various scenarios."""
        retrieved = [0, 1, 2, 3, 4]
        relevant = [0, 2]

        # Recall@1: [0] -> 1/2 = 0.5
        self.assertEqual(recall_at_k(retrieved, relevant, k=1), 0.5)
        # Recall@3: [0, 1, 2] -> 2/2 = 1.0
        self.assertEqual(recall_at_k(retrieved, relevant, k=3), 1.0)
        # Edge cases
        self.assertEqual(recall_at_k([], relevant, k=5), 0.0)
        self.assertEqual(recall_at_k(retrieved, [], k=5), 0.0)
        self.assertEqual(recall_at_k(retrieved, relevant, k=0), 0.0)

    def test_reciprocal_rank_calculation(self):
        """Test MRR / Reciprocal Rank with first relevant position."""
        # Relevant at rank 1 -> RR = 1.0
        self.assertEqual(reciprocal_rank([0, 1, 2], [0]), 1.0)
        # Relevant at rank 2 -> RR = 0.5
        self.assertEqual(reciprocal_rank([1, 0, 2], [0]), 0.5)
        # Relevant at rank 3 -> RR = 1/3
        self.assertAlmostEqual(reciprocal_rank([1, 2, 0], [0]), 1.0 / 3.0)
        # Not found -> RR = 0.0
        self.assertEqual(reciprocal_rank([1, 2, 3], [0]), 0.0)
        # Empty lists
        self.assertEqual(reciprocal_rank([], [0]), 0.0)
        self.assertEqual(reciprocal_rank([0, 1], []), 0.0)

    def test_dataset_json_schema(self):
        """Verify the main evaluation dataset.json structure and validity."""
        dataset_path = os.path.join(os.path.dirname(__file__), "..", "evaluation", "dataset.json")
        self.assertTrue(os.path.exists(dataset_path), "evaluation/dataset.json must exist")

        data = load_dataset(dataset_path)
        self.assertGreater(len(data), 0, "Dataset must not be empty")

        for item in data:
            self.assertIn("query", item)
            self.assertIn("relevant_chunks", item)
            self.assertIsInstance(item["relevant_chunks"], list)
            self.assertGreater(len(item["relevant_chunks"]), 0)
            if "category" in item:
                self.assertIn(item["category"], VALID_CATEGORIES)
            if "difficulty" in item:
                self.assertIn(item["difficulty"], VALID_DIFFICULTIES)

    def test_alpha_sweep_all_values(self):
        """Verify that alpha experiment evaluates all 11 alphas from 0.0 to 1.0."""
        expected_alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        alpha_res = run_alpha_sweep(
            chunks=self.chunks,
            dataset=self.sample_dataset,
            model=self.model,
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            alphas=expected_alphas,
            k=3
        )

        results = alpha_res["results"]
        self.assertEqual(len(results), 11)
        tested_alphas = [r["Alpha"] for r in results]
        self.assertEqual(tested_alphas, expected_alphas)

        self.assertIn("best_alpha", alpha_res)
        self.assertTrue(0.0 <= alpha_res["best_alpha"] <= 1.0)
        self.assertIn("best_metrics", alpha_res)
        self.assertIn("MRR", alpha_res["best_metrics"])

    def test_identical_corpus_evaluation(self):
        """Verify BM25, FAISS, and Hybrid are evaluated on identical queries and corpus."""
        eval_res = evaluate_retrieval_system(
            chunks=self.chunks,
            dataset=self.sample_dataset,
            model=self.model,
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            k_values=[1, 3],
            alpha=0.6
        )

        summary = eval_res["summary"]
        self.assertIn("BM25", summary)
        self.assertIn("FAISS", summary)
        self.assertIn("Hybrid", summary)

        for method in ["BM25", "FAISS", "Hybrid"]:
            self.assertIn("MRR", summary[method])
            self.assertIn("Precision@1", summary[method])
            self.assertIn("Recall@1", summary[method])
            self.assertIn("Precision@3", summary[method])
            self.assertIn("Recall@3", summary[method])
            self.assertTrue(0.0 <= summary[method]["MRR"] <= 1.0)

    def test_category_evaluation(self):
        """Verify category breakdown generates metrics for all distinct categories."""
        cat_metrics = evaluate_categories(
            chunks=self.chunks,
            dataset=self.sample_dataset,
            model=self.model,
            faiss_index=self.faiss_index,
            bm25_index=self.bm25_index,
            k=3,
            alpha=0.6
        )
        self.assertIn("Exact Keyword", cat_metrics)
        self.assertIn("Semantic", cat_metrics)
        self.assertIn("Mixed", cat_metrics)

        for cat, vals in cat_metrics.items():
            self.assertIn("BM25_MRR", vals)
            self.assertIn("FAISS_MRR", vals)
            self.assertIn("Hybrid_MRR", vals)

    def test_results_persistence_and_visualizations(self):
        """Verify that CSV exports and visualization chart generation work without error."""
        test_out_dir = os.path.join(os.path.dirname(__file__), "test_output")
        os.makedirs(test_out_dir, exist_ok=True)

        method_df = pd.DataFrame([
            {"Method": "BM25", "Precision@5": 0.3, "Recall@5": 0.6, "MRR": 0.5},
            {"Method": "FAISS", "Precision@5": 0.35, "Recall@5": 0.7, "MRR": 0.6},
            {"Method": "Hybrid", "Precision@5": 0.4, "Recall@5": 0.8, "MRR": 0.75}
        ])
        alpha_df = pd.DataFrame([
            {"Alpha": 0.0, "Precision@5": 0.3, "Recall@5": 0.6, "MRR": 0.5},
            {"Alpha": 0.5, "Precision@5": 0.4, "Recall@5": 0.8, "MRR": 0.75},
            {"Alpha": 1.0, "Precision@5": 0.35, "Recall@5": 0.7, "MRR": 0.6}
        ])
        cat_df = pd.DataFrame([
            {"Category": "Exact Keyword", "Query_Count": 1, "BM25_MRR": 0.8, "FAISS_MRR": 0.6, "Hybrid_MRR": 0.9}
        ])

        charts = generate_all_visualizations(
            method_comparison_df=method_df,
            alpha_experiment_df=alpha_df,
            category_results_df=cat_df,
            output_dir=test_out_dir
        )

        self.assertGreaterEqual(len(charts), 4)
        for cpath in charts:
            self.assertTrue(os.path.exists(cpath), f"Chart {cpath} must exist")
            self.assertGreater(os.path.getsize(cpath), 1000)

        # Cleanup test artifacts
        for cpath in charts:
            if os.path.exists(cpath):
                os.remove(cpath)
        if os.path.exists(test_out_dir):
            os.rmdir(test_out_dir)


if __name__ == "__main__":
    unittest.main()
