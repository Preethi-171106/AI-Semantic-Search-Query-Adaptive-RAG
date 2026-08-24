"""
Unit tests for modules/rag_generator.py and multi-chunk RAG features in history.py.
Covers:
A. Multi-chunk context construction
B. Correct ranking/order of chunks
C. Empty chunk handling
D. Context size handling
E. Gemini 429 fallback
F. Missing Gemini response
G. Source metadata preservation
H. History logging
I. Top-K configuration
"""

import os
import sys
import unittest
import tempfile
import pandas as pd
from unittest.mock import MagicMock

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.rag_generator import (
    build_structured_context,
    build_grounded_rag_prompt,
    compute_rag_diagnostics,
    generate_grounded_answer
)
from modules.history import save_search_history, load_search_history


class TestMultiChunkRAG(unittest.TestCase):

    def setUp(self):
        self.sample_chunks = [
            {
                "chunk_id": 10,
                "document": "Tutorial_EDIT_compressed.pdf",
                "final_rank": 1,
                "text": "A lambda function in Python is an anonymous inline function defined using the lambda keyword.",
                "hybrid_score": 0.9521,
                "semantic_score": 0.9210,
                "bm25_score": 0.9832,
                "reranker_score": 5.1234
            },
            {
                "chunk_id": 15,
                "document": "Tutorial_EDIT_compressed.pdf",
                "final_rank": 2,
                "text": "Lambda expressions can take any number of arguments, but can only have one expression.",
                "hybrid_score": 0.8842,
                "semantic_score": 0.8511,
                "bm25_score": 0.9173,
                "reranker_score": 4.5432
            },
            {
                "chunk_id": 22,
                "document": "Tutorial_EDIT_compressed.pdf",
                "final_rank": 3,
                "text": "Common use cases for lambda functions include passing small callbacks to higher-order functions like map() and filter().",
                "hybrid_score": 0.7915,
                "semantic_score": 0.7802,
                "bm25_score": 0.8028,
                "reranker_score": 3.8910
            }
        ]

    # ---------------- TEST A: MULTI-CHUNK CONTEXT CONSTRUCTION ----------------
    def test_multi_chunk_context_construction(self):
        """A. Multi-chunk context construction: builds structured [Source i] tags with metadata."""
        context = build_structured_context(self.sample_chunks, pdf_name="Tutorial_EDIT_compressed.pdf")
        
        self.assertIn("[Source 1]", context)
        self.assertIn("[Source 2]", context)
        self.assertIn("[Source 3]", context)
        self.assertIn("Document: Tutorial_EDIT_compressed.pdf", context)
        self.assertIn("Chunk ID: 11", context)  # 10 + 1
        self.assertIn("Retrieval Rank: 1", context)
        self.assertIn("Content:\nA lambda function in Python", context)

    # ---------------- TEST B: CORRECT RANKING / ORDER OF CHUNKS ----------------
    def test_ranking_order_preservation(self):
        """B. Correct ranking/order of chunks: chunks must appear sequentially in order."""
        context = build_structured_context(self.sample_chunks)
        
        pos_s1 = context.find("[Source 1]")
        pos_s2 = context.find("[Source 2]")
        pos_s3 = context.find("[Source 3]")
        
        self.assertTrue(0 <= pos_s1 < pos_s2 < pos_s3, "Sources must be strictly ordered by retrieval rank.")

    # ---------------- TEST C: EMPTY CHUNK HANDLING ----------------
    def test_empty_chunk_handling(self):
        """C. Empty chunk handling: graceful handling of empty lists or empty text."""
        empty_ctx = build_structured_context([])
        self.assertEqual(empty_ctx, "")

        mock_model = MagicMock()
        res = generate_grounded_answer(
            model=mock_model,
            query="What is a lambda?",
            retrieved_chunks=[],
            top_k=5
        )
        self.assertFalse(res["success"])
        self.assertEqual(res["error_type"], "EmptyRetrieval")
        self.assertIn("does not contain enough information", res["answer"])
        mock_model.generate_content.assert_not_called()

    # ---------------- TEST D: CONTEXT SIZE HANDLING ----------------
    def test_context_size_handling(self):
        """D. Context size handling: bounds max context chars appropriately."""
        # Restrict context to only allow first chunk
        limited_ctx = build_structured_context(self.sample_chunks, max_context_chars=180)
        self.assertIn("[Source 1]", limited_ctx)
        self.assertNotIn("[Source 3]", limited_ctx)

    # ---------------- TEST E: GEMINI 429 FALLBACK ----------------
    def test_gemini_429_quota_fallback(self):
        """E. Gemini 429 fallback: does not crash, preserves retrieved sources and explains quota status."""
        mock_model = MagicMock()
        mock_model.generate_content.side_effect = Exception("429 ResourceExhausted: Quota exceeded for gemini-2.5-flash")

        res = generate_grounded_answer(
            model=mock_model,
            query="What is a lambda function?",
            retrieved_chunks=self.sample_chunks,
            top_k=3
        )

        self.assertFalse(res["success"])
        self.assertEqual(res["error_type"], "QuotaExceeded (HTTP 429)")
        self.assertIn("Rate Limit / Quota Exceeded (HTTP 429)", res["answer"])
        self.assertEqual(len(res["sources"]), 3)
        self.assertEqual(res["sources"][0]["chunk_id"], 11)
        self.assertGreater(res["diagnostics"]["chunks_sent"], 0)

    # ---------------- TEST F: MISSING GEMINI RESPONSE / ERROR HANDLING ----------------
    def test_missing_gemini_response_and_missing_key(self):
        """F. Missing Gemini response and None model: handled gracefully."""
        # 1. Model is None (API key missing)
        res_no_model = generate_grounded_answer(
            model=None,
            query="Explain recursion",
            retrieved_chunks=self.sample_chunks,
            top_k=2
        )
        self.assertFalse(res_no_model["success"])
        self.assertEqual(res_no_model["error_type"], "APIKeyMissing")
        self.assertEqual(len(res_no_model["sources"]), 2)

        # 2. Empty response text returned
        mock_empty_resp_model = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = ""
        mock_empty_resp_model.generate_content.return_value = mock_resp

        res_empty = generate_grounded_answer(
            model=mock_empty_resp_model,
            query="Explain recursion",
            retrieved_chunks=self.sample_chunks,
            top_k=2
        )
        self.assertFalse(res_empty["success"])
        self.assertEqual(res_empty["error_type"], "EmptyResponse")

    # ---------------- TEST G: SOURCE METADATA PRESERVATION ----------------
    def test_source_metadata_preservation(self):
        """G. Source metadata preservation: verifies ranks, chunk IDs, documents, scores in output."""
        mock_model = MagicMock()
        mock_resp = MagicMock()
        mock_resp.text = "Lambda functions are anonymous single-expression functions in Python [Source 1, Source 2]."
        mock_model.generate_content.return_value = mock_resp

        res = generate_grounded_answer(
            model=mock_model,
            query="What is a lambda?",
            retrieved_chunks=self.sample_chunks,
            pdf_name="Tutorial_EDIT_compressed.pdf",
            search_method="Query-Adaptive Hybrid",
            top_k=3
        )

        self.assertTrue(res["success"])
        self.assertEqual(len(res["sources"]), 3)
        self.assertEqual(res["sources"][0]["rank"], 1)
        self.assertEqual(res["sources"][0]["document"], "Tutorial_EDIT_compressed.pdf")
        self.assertEqual(res["sources"][0]["score"], 5.1234)
        self.assertEqual(res["sources"][0]["chunk_id"], 11)

    # ---------------- TEST H: HISTORY LOGGING ----------------
    def test_history_logging_with_multi_chunk_fields(self):
        """H. History logging: saves and reloads multi-chunk context fields cleanly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            test_csv = os.path.join(tmpdir, "test_search_history.csv")
            
            # Save a search record
            save_search_history(
                query="What is a lambda function?",
                answer="A lambda function is an anonymous inline function.",
                pdf_name="Tutorial_EDIT_compressed.pdf",
                chunk=11,
                similarity=95.21,
                search_mode="🧠 Adaptive Hybrid Search",
                bm25_score=0.9832,
                semantic_score=0.9210,
                hybrid_score=0.9521,
                alpha=0.4,
                top_k=5,
                candidate_k=30,
                reranker_score=5.1234,
                initial_rank=1,
                final_rank=1,
                query_type="Mixed",
                agreement=0.5,
                reranking_used=True,
                reranking_reason="Agreement < threshold",
                latency_ms=45.2,
                context_chunks=5,
                generation_succeeded=True,
                gemini_error=None,
                history_file=test_csv
            )

            df = load_search_history(test_csv)
            self.assertEqual(len(df), 1)
            self.assertIn("Context Chunks", df.columns)
            self.assertIn("Generation Succeeded", df.columns)
            self.assertEqual(int(df.iloc[0]["Context Chunks"]), 5)
            self.assertEqual(bool(df.iloc[0]["Generation Succeeded"]), True)

            # Test appending a 429 failure record
            save_search_history(
                query="Second query",
                answer="Quota exceeded",
                pdf_name="Tutorial_EDIT_compressed.pdf",
                chunk=12,
                similarity=80.0,
                context_chunks=3,
                generation_succeeded=False,
                gemini_error="QuotaExceeded (HTTP 429)",
                history_file=test_csv
            )

            df_updated = load_search_history(test_csv)
            self.assertEqual(len(df_updated), 2)
            self.assertEqual(bool(df_updated.iloc[1]["Generation Succeeded"]), False)
            self.assertEqual(df_updated.iloc[1]["Gemini Error"], "QuotaExceeded (HTTP 429)")

    # ---------------- TEST I: TOP-K CONFIGURATION ----------------
    def test_top_k_configuration_propagation(self):
        """I. Top-K configuration: ensures only top_k chunks are formatted and sent to LLM."""
        prompt_k2 = build_structured_context(self.sample_chunks[:2])
        prompt_k3 = build_structured_context(self.sample_chunks[:3])

        self.assertIn("[Source 2]", prompt_k2)
        self.assertNotIn("[Source 3]", prompt_k2)

        self.assertIn("[Source 3]", prompt_k3)


if __name__ == "__main__":
    unittest.main()
