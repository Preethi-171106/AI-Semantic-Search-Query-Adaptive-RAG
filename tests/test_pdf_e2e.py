import sys
import os
import unittest
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.bm25_search import create_bm25_index, bm25_search
from modules.semantic_search import create_faiss_index, semantic_search
from modules.hybrid_search import hybrid_search, get_search_breakdown
from evaluation.evaluate import run_benchmark_evaluation


class TestPdfEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        pdf_path = os.path.join(os.path.dirname(__file__), "..", "Data", "Tutorial_EDIT_compressed.pdf")
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found at {pdf_path}")

        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages[:10]:  # first 10 pages for speedy testing
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
        cls.chunks = splitter.split_text(text)
        cls.model = SentenceTransformer("all-MiniLM-L6-v2")
        cls.embeddings = cls.model.encode(cls.chunks)
        cls.faiss_index = create_faiss_index(cls.embeddings)
        cls.bm25_index = create_bm25_index(cls.chunks)

    def test_pdf_hybrid_search(self):
        self.assertGreater(len(self.chunks), 0)
        query = "Python programming variables functions"
        results = hybrid_search(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.6, top_k=5
        )
        self.assertEqual(len(results), min(5, len(self.chunks)))
        for r in results:
            self.assertIn("hybrid_score", r)
            self.assertIn("semantic_score", r)
            self.assertIn("bm25_score", r)
            self.assertTrue(0.0 <= r["hybrid_score"] <= 1.0)

    def test_pdf_search_breakdown(self):
        query = "loop iteration statements"
        breakdown = get_search_breakdown(
            self.chunks, query, self.model, self.faiss_index, self.bm25_index, alpha=0.6, top_k=3
        )
        self.assertEqual(len(breakdown["hybrid"]), min(3, len(self.chunks)))
        self.assertEqual(len(breakdown["semantic"]), min(3, len(self.chunks)))
        self.assertEqual(len(breakdown["bm25"]), min(3, len(self.chunks)))

    def test_pdf_benchmark_evaluation(self):
        eval_dataset = [
            {"query": "data types integers and strings", "relevant_chunks": [0, 1, 2]}
        ]
        summary = run_benchmark_evaluation(
            self.chunks, eval_dataset, self.model, self.faiss_index, self.bm25_index, k=3, alpha=0.6
        )
        self.assertIn("BM25 Keyword", summary)
        self.assertIn("Semantic (FAISS)", summary)
        self.assertIn("Hybrid Search", summary)
        for method, vals in summary.items():
            self.assertIn("Precision@3", vals)
            self.assertIn("Recall@3", vals)
            self.assertIn("MRR", vals)


if __name__ == "__main__":
    unittest.main()
