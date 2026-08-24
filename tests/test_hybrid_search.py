"""
Unit tests for modules/hybrid_search.py
Verifies score normalization, convex combination formula, error handling,
return structures, and edge cases.
"""

import sys
import os
import unittest
import numpy as np

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.hybrid_search import normalize_scores, hybrid_search, HybridSearchResult, get_search_breakdown


class TestHybridSearchModule(unittest.TestCase):

    def test_normalize_scores_standard(self):
        scores = [10.0, 20.0, 30.0, 40.0, 50.0]
        normalized = normalize_scores(scores)
        expected = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        np.testing.assert_allclose(normalized, expected, atol=1e-5)

    def test_normalize_scores_edge_cases(self):
        # Empty array
        np.testing.assert_array_equal(normalize_scores([]), np.array([]))
        
        # Single element positive
        np.testing.assert_array_equal(normalize_scores([5.0]), np.array([1.0]))
        
        # Single element zero / negative
        np.testing.assert_array_equal(normalize_scores([0.0]), np.array([0.0]))
        np.testing.assert_array_equal(normalize_scores([-3.0]), np.array([0.0]))

        # Constant array (all equal)
        np.testing.assert_array_equal(normalize_scores([4.0, 4.0, 4.0]), np.array([1.0, 1.0, 1.0]))
        np.testing.assert_array_equal(normalize_scores([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]))

        # Array with NaN / Inf
        dirty = np.array([np.nan, 2.0, np.inf, 4.0])
        cleaned_norm = normalize_scores(dirty)
        self.assertTrue(np.all(np.isfinite(cleaned_norm)))
        self.assertTrue(np.all(cleaned_norm >= 0.0) and np.all(cleaned_norm <= 1.0))

    def test_normalize_scores_invalid_input(self):
        with self.assertRaises(ValueError):
            normalize_scores(["invalid", "strings"])

    def test_hybrid_search_formula_and_returns(self):
        bm25_scores = [10.0, 0.0, 5.0, 20.0]
        dense_scores = [0.2, 0.8, 0.5, 0.1]
        alpha = 0.7

        # Normalization:
        # BM25: min=0, max=20 -> [0.5, 0.0, 0.25, 1.0]
        # Dense: min=0.1, max=0.8 -> [0.1/0.7=0.142857, 0.7/0.7=1.0, 0.4/0.7=0.571428, 0.0]
        # Formula: S_hybrid = alpha * Dense + (1 - alpha) * BM25
        # Doc 0: 0.7 * 0.142857 + 0.3 * 0.5 = 0.1 + 0.15 = 0.25
        # Doc 1: 0.7 * 1.0 + 0.3 * 0.0 = 0.70
        # Doc 2: 0.7 * 0.571428 + 0.3 * 0.25 = 0.40 + 0.075 = 0.475
        # Doc 3: 0.7 * 0.0 + 0.3 * 1.0 = 0.30

        result = hybrid_search(
            bm25_scores=bm25_scores,
            dense_scores=dense_scores,
            alpha=alpha,
            top_k=4
        )

        self.assertIsInstance(result, HybridSearchResult)
        # Expected ranking: Doc 1 (0.70), Doc 2 (0.475), Doc 3 (0.30), Doc 0 (0.25)
        self.assertEqual(result.top_indices, [1, 2, 3, 0])
        self.assertAlmostEqual(result.final_scores[0], 0.70, places=4)
        self.assertAlmostEqual(result.final_scores[1], 0.475, places=4)
        self.assertAlmostEqual(result.final_scores[2], 0.30, places=4)
        self.assertAlmostEqual(result.final_scores[3], 0.25, places=4)

        # Verify key-based access
        self.assertEqual(result["top_indices"], [1, 2, 3, 0])
        self.assertEqual(result["final_scores"], result.final_scores)
        self.assertEqual(result["bm25_scores"], result.bm25_scores)
        self.assertEqual(result["dense_scores"], result.dense_scores)
        self.assertEqual(result["hybrid_scores"], result.hybrid_scores)

        # Verify individual score components for top-1 (Doc 1)
        self.assertAlmostEqual(result.bm25_scores[0], 0.0, places=4)
        self.assertAlmostEqual(result.dense_scores[0], 1.0, places=4)
        self.assertAlmostEqual(result.hybrid_scores[0], 0.70, places=4)

        # Verify list iteration
        self.assertEqual(result[0]["chunk_id"], 1)
        self.assertAlmostEqual(result[0]["hybrid_score"], 0.70, places=4)
        self.assertAlmostEqual(result[0]["bm25_score"], 0.0, places=4)
        self.assertAlmostEqual(result[0]["dense_score"], 1.0, places=4)

    def test_hybrid_search_alpha_extremes(self):
        bm25_scores = [10.0, 50.0, 20.0]
        dense_scores = [0.9, 0.1, 0.4]

        # Alpha = 0.0 (Pure BM25)
        res_bm25 = hybrid_search(bm25_scores=bm25_scores, dense_scores=dense_scores, alpha=0.0, top_k=3)
        self.assertEqual(res_bm25.top_indices[0], 1)  # Highest BM25
        self.assertAlmostEqual(res_bm25.final_scores[0], 1.0, places=4)

        # Alpha = 1.0 (Pure Dense)
        res_dense = hybrid_search(bm25_scores=bm25_scores, dense_scores=dense_scores, alpha=1.0, top_k=3)
        self.assertEqual(res_dense.top_indices[0], 0)  # Highest Dense
        self.assertAlmostEqual(res_dense.final_scores[0], 1.0, places=4)

    def test_dimension_mismatch_error(self):
        with self.assertRaises(ValueError):
            hybrid_search(bm25_scores=[1.0, 2.0], dense_scores=[1.0, 2.0, 3.0])

    def test_empty_scores(self):
        res = hybrid_search(bm25_scores=[], dense_scores=[])
        self.assertEqual(len(res), 0)
        self.assertEqual(res.top_indices, [])
        self.assertEqual(res.final_scores, [])

    def test_to_dataframe_and_dict(self):
        bm25_scores = [10.0, 20.0]
        dense_scores = [0.8, 0.4]
        res = hybrid_search(bm25_scores=bm25_scores, dense_scores=dense_scores, alpha=0.5, top_k=2)

        d = res.to_dict()
        self.assertIn("top_indices", d)
        self.assertIn("final_scores", d)
        self.assertIn("bm25_scores", d)
        self.assertIn("dense_scores", d)
        self.assertIn("hybrid_scores", d)

        df = res.to_dataframe()
        self.assertEqual(len(df), 2)


if __name__ == "__main__":
    unittest.main()
