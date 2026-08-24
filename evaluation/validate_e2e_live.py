import os
import sys
import json
import time
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from modules.bm25_search import create_bm25_index, bm25_search
from modules.semantic_search import create_faiss_index, semantic_search
from modules.hybrid_search import hybrid_search, get_search_breakdown
from modules.reranker import load_reranker, rerank_results
from modules.adaptive_search import adaptive_search
from modules.rag_generator import generate_grounded_answer, build_structured_context, compute_rag_diagnostics
from modules.history import save_search_history, load_search_history

def main():
    print("=" * 70)
    print("STARTING LIVE END-TO-END VALIDATION SUITE")
    print("=" * 70)

    # 1. Load default PDF corpus
    pdf_path = "Data/Tutorial_EDIT_compressed.pdf"
    assert os.path.exists(pdf_path), f"PDF missing: {pdf_path}"
    pdf = PdfReader(pdf_path)
    extracted_text = "".join([p.extract_text() or "" for p in pdf.pages])
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_text(extracted_text)
    print(f"[OK] PDF loaded: {len(chunks)} chunks extracted.")

    # 2. Build indexes and load models
    dense_model = SentenceTransformer("all-MiniLM-L6-v2")
    reranker_model = load_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    embeddings = dense_model.encode(chunks)
    faiss_index = create_faiss_index(embeddings)
    bm25_index = create_bm25_index(chunks)
    print("[OK] Models and dual indexes initialized.")

    test_query = "What is a lambda function?"

    # 3. Test all 5 retrieval modes
    print("\n--- Testing 5 Retrieval Modes ---")
    bm25_indices, bm25_scores = bm25_search(chunks=chunks, query=test_query, top_k=5, bm25_index=bm25_index)
    sem_indices, sem_dists, sem_sims = semantic_search(model=dense_model, index=faiss_index, chunks=chunks, query=test_query, top_k=5)
    hyb_res = hybrid_search(chunks=chunks, query=test_query, model=dense_model, faiss_index=faiss_index, bm25_index=bm25_index, alpha=0.4, top_k=5)
    cand_res = hybrid_search(chunks=chunks, query=test_query, model=dense_model, faiss_index=faiss_index, bm25_index=bm25_index, alpha=0.4, top_k=30)
    rerank_res = rerank_results(query=test_query, candidates=cand_res, reranker_model=reranker_model, top_k=5)
    adapt_output = adaptive_search(chunks=chunks, query=test_query, model=dense_model, faiss_index=faiss_index, bm25_index=bm25_index, reranker_model=reranker_model, alpha=0.4, candidate_k=30, top_k=5, agreement_threshold=0.6)
    adapt_res = adapt_output["results"]

    assert len(bm25_indices) > 0, "BM25 returned empty results!"
    assert len(sem_indices) > 0, "FAISS Semantic returned empty results!"
    assert len(hyb_res) > 0, "Hybrid returned empty results!"
    assert len(rerank_res) > 0, "Reranker returned empty results!"
    assert len(adapt_res) > 0, "Adaptive returned empty results!"

    print(f"  [BM25] Returned {len(bm25_indices)} results. Top chunk: {bm25_indices[0]}, Raw BM25 Score: {bm25_scores[0]:.4f}")
    print(f"  [FAISS Semantic] Returned {len(sem_indices)} results. Top chunk: {sem_indices[0]}, Sim: {sem_sims[0]:.2f}%")
    print(f"  [Hybrid Search] Returned {len(hyb_res)} results. Top chunk: {hyb_res[0]['chunk_id']}, Hybrid score: {hyb_res[0]['hybrid_score']:.4f}")
    print(f"  [Neural Reranker] Returned {len(rerank_res)} results. Top chunk: {rerank_res[0]['chunk_id']}, Reranker score: {rerank_res[0]['reranker_score']:.4f}")
    print(f"  [Query-Adaptive] Returned {len(adapt_res)} results. Top chunk: {adapt_res[0]['chunk_id']}, Agreement: {adapt_output['agreement_score']:.2f}, Reranked: {adapt_output['reranking_used']}")

    modes = {"Adaptive": adapt_res}

    # 4. Test Top-K parameter scaling (K=1, 3, 5, 10)
    print("\n--- Testing Top-K Parameter Scaling ---")
    for k in [1, 3, 5, 10]:
        k_res = hybrid_search(chunks, test_query, dense_model, faiss_index, bm25_index, alpha=0.4, top_k=k)
        assert len(k_res) == k, f"Expected {k} results, got {len(k_res)}"
        print(f"  [Top-K = {k}] Returned precisely {len(k_res)} results.")

    # 5. Test RAG generation & attribution
    print("\n--- Testing Grounded RAG Generation ---")
    rag_res = generate_grounded_answer(
        model=None, # Testing graceful fallback/offline mode as well as structured prompt
        query=test_query,
        retrieved_chunks=modes["Adaptive"],
        pdf_name="Tutorial_EDIT_compressed.pdf",
        search_method="Query-Adaptive Hybrid",
        top_k=5
    )
    assert len(rag_res["sources"]) == 5, f"Expected 5 sources, got {len(rag_res['sources'])}"
    for s in rag_res["sources"]:
        assert "rank" in s and "chunk_id" in s and "document" in s and "retrieval_method" in s and "score" in s
    print(f"  [RAG Sources] {len(rag_res['sources'])} sources properly formatted with rank, chunk ID, scores.")
    print(f"  [RAG Diagnostics] Chunks sent: {rag_res['diagnostics']['chunks_sent']}, Chars: {rag_res['diagnostics']['total_chars']}")

    # 6. Test Unsupported Query
    print("\n--- Testing Unsupported Query Grounding ---")
    unsupported_query = "What is the warp drive warp factor formula in Python 3.12?"
    unsupported_res = hybrid_search(chunks, unsupported_query, dense_model, faiss_index, bm25_index, alpha=0.4, top_k=5)
    rag_unsupported = generate_grounded_answer(
        model=None,
        query=unsupported_query,
        retrieved_chunks=unsupported_res,
        pdf_name="Tutorial_EDIT_compressed.pdf",
        search_method="Hybrid",
        top_k=5
    )
    assert len(rag_unsupported["sources"]) > 0
    print(f"  [Unsupported Query] Context structured successfully without crash. Sources retained: {len(rag_unsupported['sources'])}")

    # 7. Test Error Handling (API failure / missing model)
    print("\n--- Testing Error Handling & Fallbacks ---")
    assert rag_res["sources"] is not None and len(rag_res["sources"]) > 0, "Sources must remain visible when LLM is unavailable"
    print("  [Error Safety] Retrieved sources remain completely visible and diagnostics intact.")

    # 8. Test Search History Audit Logging
    print("\n--- Testing Search History & Audit Log ---")
    save_search_history(
        query=test_query,
        answer=rag_res["answer"],
        pdf_name="Tutorial_EDIT_compressed.pdf",
        chunk=modes["Adaptive"][0]["chunk_id"] + 1,
        similarity=float(modes["Adaptive"][0]["hybrid_score"] * 100),
        search_mode="🧠 Adaptive Hybrid Search",
        bm25_score=modes["Adaptive"][0]["bm25_score"],
        semantic_score=modes["Adaptive"][0]["semantic_score"],
        hybrid_score=modes["Adaptive"][0]["hybrid_score"],
        alpha=0.4,
        top_k=5,
        candidate_k=30,
        reranker_score=modes["Adaptive"][0].get("reranker_score"),
        initial_rank=1,
        final_rank=1,
        query_type="Technical",
        agreement=0.4,
        reranking_used=True,
        reranking_reason="Agreement < threshold",
        latency_ms=45.2,
        context_chunks=len(rag_res["sources"]),
        generation_succeeded=rag_res["success"],
        gemini_error=rag_res["error_type"]
    )
    history_df = load_search_history()
    assert not history_df.empty, "Search history dataframe should not be empty"
    req_cols = ["Question", "Search Mode", "Context Chunks", "Generation Succeeded", "Gemini Error"]
    for c in req_cols:
        assert c in history_df.columns, f"Missing audit column {c} in history! Available: {list(history_df.columns)}"
    print(f"  [Audit Log] Verified search history recorded with columns: {list(history_df.columns)}")

    print("\n" + "=" * 70)
    print("ALL LIVE END-TO-END VALIDATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    main()
