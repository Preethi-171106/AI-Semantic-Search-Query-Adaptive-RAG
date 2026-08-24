"""
Unit tests for modules/rag_evaluator.py.
Minimum 15 comprehensive tests covering all required evaluation metrics and edge cases:
1. Empty answer
2. Empty context
3. Fully grounded answer
4. Unsupported answer
5. Partial grounding
6. Citation exists
7. Citation missing
8. Invalid citation
9. Context utilization
10. Score bounds
11. Zero division protection
12. Latency calculations
13. Generation failure
14. JSON serialization
15. Dataset validation
"""

import os
import sys
import json
import unittest

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.rag_evaluator import (
    evaluate_groundedness,
    detect_unsupported_claims,
    evaluate_context_relevance,
    evaluate_answer_relevance,
    evaluate_citation_accuracy,
    compute_context_utilization,
    compute_generation_success_rate,
    compute_rag_latency_metrics,
    compute_composite_rag_quality,
    evaluate_rag_record,
    FALLBACK_OUT_OF_CONTEXT_PHRASE
)


class TestRAGEvaluator(unittest.TestCase):

    def setUp(self):
        self.sample_context = (
            "[Source 1]\n"
            "Document: Tutorial_EDIT_compressed.pdf\n"
            "Chunk ID: 131\n"
            "Retrieval Rank: 1\n"
            "Content:\n"
            "Small anonymous functions can be created with the lambda keyword. "
            "These functions are called lambda functions and are syntactically restricted to a single expression. "
            "Semantically, they are just syntactic sugar for a normal function definition.\n\n"
            "[Source 2]\n"
            "Document: Tutorial_EDIT_compressed.pdf\n"
            "Chunk ID: 132\n"
            "Retrieval Rank: 2\n"
            "Content:\n"
            "Like nested function definitions, lambda functions can reference variables from the containing scope."
        )

        self.sample_sources = [
            {"rank": 1, "document": "Tutorial_EDIT_compressed.pdf", "chunk_id": 131},
            {"rank": 2, "document": "Tutorial_EDIT_compressed.pdf", "chunk_id": 132}
        ]

    # 1. Test Empty Answer
    def test_empty_answer(self):
        """Test 1: Empty answer returns 0.0 groundedness and zero claim count."""
        res = evaluate_groundedness("", self.sample_context)
        self.assertEqual(res["groundedness_score"], 0.0)
        self.assertEqual(res["unsupported_claim_count"], 0)
        
        ar = evaluate_answer_relevance("What is a lambda?", "")
        self.assertEqual(ar, 0.0)

    # 2. Test Empty Context
    def test_empty_context(self):
        """Test 2: Non-empty answer with empty context produces 0.0 groundedness."""
        answer = "A lambda function is an anonymous inline function."
        res = evaluate_groundedness(answer, "")
        self.assertEqual(res["groundedness_score"], 0.0)
        self.assertGreater(res["unsupported_claim_count"], 0)

        # But fallback phrase is faithful when context is empty
        fallback_res = evaluate_groundedness(
            "The retrieved PDF context does not contain enough information to answer this question.",
            ""
        )
        self.assertEqual(fallback_res["groundedness_score"], 1.0)
        self.assertEqual(fallback_res["unsupported_claim_count"], 0)

    # 3. Test Fully Grounded Answer
    def test_fully_grounded_answer(self):
        """Test 3: Fully grounded answer matches context claims and returns high groundedness."""
        answer = (
            "Small anonymous functions can be created with the lambda keyword [Source 1]. "
            "They are syntactically restricted to a single expression and act as syntactic sugar."
        )
        res = evaluate_groundedness(answer, self.sample_context)
        self.assertGreaterEqual(res["groundedness_score"], 0.90)
        self.assertEqual(res["unsupported_claim_count"], 0)

    # 4. Test Unsupported Answer
    def test_unsupported_answer(self):
        """Test 4: Answer containing completely ungrounded fabricated statements."""
        answer = "Quantum supercomputers in Python utilize subatomic qubits to process parallel universes."
        unsupported_claims, hallucination_rate = detect_unsupported_claims(answer, self.sample_context)
        self.assertGreaterEqual(hallucination_rate, 0.80)
        self.assertGreaterEqual(len(unsupported_claims), 1)

    # 5. Test Partial Grounding
    def test_partial_grounding(self):
        """Test 5: Answer with one supported sentence and one fabricated sentence."""
        answer = (
            "Small anonymous functions can be created with the lambda keyword. "
            "Python lambda expressions automatically fly rockets to Mars on Tuesdays."
        )
        res = evaluate_groundedness(answer, self.sample_context)
        self.assertTrue(0.30 <= res["groundedness_score"] <= 0.70)
        self.assertEqual(res["unsupported_claim_count"], 1)

    # 6. Test Citation Exists
    def test_citation_exists(self):
        """Test 6: Answer citing existing sources in source list returns 1.0 citation accuracy."""
        answer = "Lambda functions are created with the lambda keyword [Source 1] and reference outer variables [Source 2]."
        cit_acc = evaluate_citation_accuracy(answer, self.sample_sources)
        self.assertEqual(cit_acc, 1.0)

    # 7. Test Citation Missing
    def test_citation_missing(self):
        """Test 7: Answer with no citation tags returns valid 1.0 default for general text."""
        answer = "Lambda functions are anonymous functions."
        cit_acc = evaluate_citation_accuracy(answer, self.sample_sources)
        self.assertEqual(cit_acc, 1.0)

    # 8. Test Invalid Citation
    def test_invalid_citation(self):
        """Test 8: Answer citing non-existent sources (e.g. Source 99) is penalized."""
        answer = "Lambda functions operate via quantum circuits [Source 99]."
        cit_acc = evaluate_citation_accuracy(answer, self.sample_sources)
        self.assertEqual(cit_acc, 0.0)

        answer_mixed = "Lambda functions are small [Source 1], but operate in orbit [Source 42]."
        cit_acc_mixed = evaluate_citation_accuracy(answer_mixed, self.sample_sources)
        self.assertEqual(cit_acc_mixed, 0.5)

    # 9. Test Context Utilization
    def test_context_utilization(self):
        """Test 9: Context utilization accurately reflects token transfer density."""
        answer = "Lambda functions are small anonymous functions restricted to a single expression."
        util = compute_context_utilization(answer, self.sample_context)
        self.assertGreater(util, 0.60)
        self.assertLessEqual(util, 1.0)

        # Fallback string has 0.0 utilization
        util_fallback = compute_context_utilization(
            "The retrieved PDF context does not contain enough information to answer this question.",
            self.sample_context
        )
        self.assertEqual(util_fallback, 0.0)

    # 10. Test Score Bounds
    def test_score_bounds(self):
        """Test 10: All evaluation scores are strictly bounded within [0.0, 1.0]."""
        query = "What is lambda?"
        answer = "Anonymous functions defined with lambda expression."
        record = evaluate_rag_record(
            query=query,
            answer=answer,
            retrieved_context=self.sample_context,
            sources=self.sample_sources,
            expected_answer="Anonymous small function with lambda keyword.",
            required_concepts=["lambda", "anonymous", "function"]
        )

        for metric_name in [
            "groundedness_score",
            "context_relevance_score",
            "answer_relevance_score",
            "citation_accuracy",
            "context_utilization",
            "hallucination_rate",
            "composite_rag_quality"
        ]:
            val = record[metric_name]
            self.assertTrue(0.0 <= val <= 1.0, f"Metric {metric_name} with value {val} is outside [0.0, 1.0]")

    # 11. Test Zero Division Protection
    def test_zero_division_protection(self):
        """Test 11: Edge cases with empty strings or empty lists do not throw ZeroDivisionError."""
        self.assertEqual(compute_generation_success_rate([]), 0.0)
        
        lat_res = compute_rag_latency_metrics([])
        self.assertEqual(lat_res["mean_end_to_end_latency_ms"], 0.0)
        self.assertEqual(lat_res["std_end_to_end_latency_ms"], 0.0)

        comp = compute_composite_rag_quality(0, 0, 0, 0)
        self.assertEqual(comp, 0.0)

    # 12. Test Latency Calculations
    def test_latency_calculations(self):
        """Test 12: Granular latency metrics calculate correct averages and E2E sums."""
        records = [
            {"retrieval_latency_ms": 10.0, "generation_latency_ms": 500.0, "end_to_end_latency_ms": 510.0},
            {"retrieval_latency_ms": 20.0, "generation_latency_ms": 600.0, "end_to_end_latency_ms": 620.0}
        ]
        metrics = compute_rag_latency_metrics(records)
        self.assertEqual(metrics["mean_retrieval_latency_ms"], 15.0)
        self.assertEqual(metrics["mean_generation_latency_ms"], 550.0)
        self.assertEqual(metrics["mean_end_to_end_latency_ms"], 565.0)
        self.assertGreater(metrics["std_end_to_end_latency_ms"], 0.0)

    # 13. Test Generation Failure Handling
    def test_generation_failure_handling(self):
        """Test 13: Generation failure records preserve retrieval and mark failure flag."""
        record = evaluate_rag_record(
            query="What is a lambda function?",
            answer="⚠️ Rate Limit / Quota Exceeded (HTTP 429)",
            retrieved_context=self.sample_context,
            sources=self.sample_sources,
            generation_success=False
        )
        self.assertFalse(record["generation_success"])
        self.assertIn("context_relevance_score", record)
        self.assertGreater(record["context_relevance_score"], 0.0)

    # 14. Test JSON Serialization
    def test_json_serialization(self):
        """Test 14: Evaluated record dictionary is 100% JSON serializable."""
        record = evaluate_rag_record(
            query="What is a lambda function?",
            answer="Anonymous functions defined with lambda [Source 1].",
            retrieved_context=self.sample_context,
            sources=self.sample_sources,
            retrieval_latency_ms=12.5,
            generation_latency_ms=450.2,
            generation_success=True
        )
        try:
            dumped = json.dumps(record)
            loaded = json.loads(dumped)
            self.assertEqual(loaded["generation_success"], True)
            self.assertEqual(loaded["citation_accuracy"], 1.0)
        except Exception as e:
            self.fail(f"JSON serialization failed: {e}")

    # 15. Test RAG Dataset Validation
    def test_rag_dataset_validation(self):
        """Test 15: Validates that evaluation/rag_dataset.json contains 18 valid queries with all required fields."""
        dataset_path = os.path.join(os.path.dirname(__file__), "..", "evaluation", "rag_dataset.json")
        self.assertTrue(os.path.exists(dataset_path), "rag_dataset.json must exist")

        with open(dataset_path, "r", encoding="utf-8") as f:
            rag_data = json.load(f)

        self.assertEqual(len(rag_data), 18, "RAG dataset must contain exactly 18 benchmark queries")
        for item in rag_data:
            self.assertIn("query_id", item)
            self.assertIn("query", item)
            self.assertIn("category", item)
            self.assertIn("relevant_chunk_ids", item)
            self.assertIn("expected_answer", item)
            self.assertIn("required_concepts", item)
            self.assertGreater(len(item["query"].strip()), 0)
            self.assertGreater(len(item["expected_answer"].strip()), 0)
            self.assertGreater(len(item["required_concepts"]), 0)


if __name__ == "__main__":
    unittest.main()
