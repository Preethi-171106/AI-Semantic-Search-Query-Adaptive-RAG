import time
import logging
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder

from modules.bm25_search import bm25_search, get_bm25_scores
from modules.semantic_search import semantic_search, get_semantic_all_scores
from modules.hybrid_search import hybrid_search, min_max_normalize
from modules.reranker import load_reranker, rerank_results
from modules.query_analyzer import compute_bm25_faiss_agreement, analyze_query_characteristics

logger = logging.getLogger(__name__)

# Default transparent thresholds
DEFAULT_AGREEMENT_THRESHOLD = 0.4
DEFAULT_AGREEMENT_N = 10
DEFAULT_BM25_STRENGTH_THRESHOLD = 0.6


def evaluate_adaptive_decision(
    agreement_score: float,
    query_features: Dict[str, Any],
    agreement_threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
    bm25_strength_threshold: float = DEFAULT_BM25_STRENGTH_THRESHOLD
) -> Tuple[bool, str]:
    """
    Transparent rule-based decision logic for selective neural reranking.
    
    Rule:
        - If BM25 and FAISS have high overlap (agreement >= threshold) AND strong lexical evidence is present:
          -> Retain Hybrid only (preserves exact syntax order, saves latency).
        - If BM25 and FAISS diverge (agreement < threshold) or the query is semantic/conceptual:
          -> Invoke Cross-Encoder neural reranker to resolve ambiguous candidate rankings.
          
    Note: Ground-truth relevance labels are strictly NOT used at query time.
    """
    bm25_max = query_features.get("bm25_top_score", 0.0)
    tech_density = query_features.get("technical_term_density", 0.0)
    query_type = query_features.get("inferred_query_type", "General")

    # High agreement + strong keyword presence -> Hybrid only
    if agreement_score >= agreement_threshold:
        if bm25_max >= bm25_strength_threshold or tech_density >= 0.35 or query_type == "Exact Keyword":
            return False, f"High BM25/FAISS agreement ({agreement_score:.2f} >= {agreement_threshold:.2f}) with strong lexical confidence; fast Hybrid retained."
        return False, f"High retrieval agreement ({agreement_score:.2f} >= {agreement_threshold:.2f}); candidate pool is consistent."

    # Low agreement or challenging divergence -> Rerank
    if query_type == "Challenging" or agreement_score < agreement_threshold:
        return True, f"Low BM25/FAISS agreement ({agreement_score:.2f} < {agreement_threshold:.2f}); neural Cross-Encoder invoked to resolve divergent retrieval signals."

    return True, f"Selective reranking triggered based on query ambiguity."


def adaptive_search(
    chunks: List[str],
    query: str,
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    reranker_model: Optional[CrossEncoder] = None,
    alpha: float = 0.4,
    candidate_k: int = 30,
    top_k: int = 5,
    agreement_threshold: float = DEFAULT_AGREEMENT_THRESHOLD,
    agreement_n: int = DEFAULT_AGREEMENT_N,
    bm25_strength_threshold: float = DEFAULT_BM25_STRENGTH_THRESHOLD
) -> Dict[str, Any]:
    """
    Execute Query-Adaptive Hybrid Retrieval with Selective Cross-Encoder Reranking.
    
    Parameters:
        chunks: List of document chunks.
        query: Search query string.
        model: SentenceTransformer embedding model.
        faiss_index: Precomputed FAISS index.
        bm25_index: Precomputed BM25 index.
        reranker_model: Preloaded CrossEncoder model.
        alpha: Semantic weight for Hybrid fusion (default: 0.4).
        candidate_k: Candidate pool size for reranking (default: 30).
        top_k: Final top-K results to return (default: 5).
        agreement_threshold: Threshold for BM25/FAISS agreement (default: 0.4).
        agreement_n: Top-N window for agreement overlap (default: 10).
        bm25_strength_threshold: Lexical score confidence threshold (default: 0.6).
        
    Returns:
        Dict: {
            "results": List of ranked chunk dicts with scores and ranks,
            "search_mode": "Adaptive (Hybrid only)" | "Adaptive (Hybrid + Reranker)",
            "reranking_used": bool,
            "decision_reason": str,
            "agreement_score": float,
            "query_features": dict,
            "latency_ms": dict
        }
    """
    start_total_time = time.perf_counter()

    if not chunks or not query or not query.strip():
        return {
            "results": [],
            "search_mode": "Adaptive Hybrid Search",
            "reranking_used": False,
            "decision_reason": "Empty query or corpus",
            "agreement_score": 0.0,
            "query_features": {},
            "latency_ms": {"retrieval_ms": 0.0, "reranking_ms": 0.0, "total_ms": 0.0}
        }

    clean_query = query.strip()
    num_chunks = len(chunks)
    eff_n = min(agreement_n, num_chunks)

    # 1. Measure Retrieval Signals (BM25 and FAISS Top-N)
    start_ret_time = time.perf_counter()
    bm25_top_ids, bm25_scores = bm25_search(chunks, clean_query, top_k=eff_n, bm25_index=bm25_index)
    faiss_top_ids, _, faiss_sims = semantic_search(model, faiss_index, chunks, clean_query, top_k=eff_n)
    
    # 2. Compute Agreement & Linguistic Features
    agreement_score = compute_bm25_faiss_agreement(bm25_top_ids, faiss_top_ids, n=eff_n)
    query_features = analyze_query_characteristics(
        query=clean_query,
        bm25_top_scores=bm25_scores,
        faiss_top_scores=faiss_sims,
        agreement_score=agreement_score
    )

    # 3. Transparent Adaptive Decision
    rerank_decision, decision_reason = evaluate_adaptive_decision(
        agreement_score=agreement_score,
        query_features=query_features,
        agreement_threshold=agreement_threshold,
        bm25_strength_threshold=bm25_strength_threshold
    )

    retrieval_time_ms = (time.perf_counter() - start_ret_time) * 1000.0
    reranking_time_ms = 0.0
    final_results = []

    # 4. Route Query
    if rerank_decision:
        search_mode = "Adaptive (Hybrid + Reranker)"
        effective_cand_k = min(candidate_k, num_chunks)
        
        # Stage 1: Candidate Generation
        candidates = hybrid_search(
            chunks=chunks,
            query=clean_query,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            alpha=alpha,
            top_k=effective_cand_k
        )

        # Stage 2: Cross-Encoder Reranking
        start_rerank_time = time.perf_counter()
        if reranker_model is None:
            reranker_model = load_reranker()
        
        final_results = rerank_results(
            query=clean_query,
            candidates=candidates,
            reranker_model=reranker_model,
            top_k=top_k
        )
        reranking_time_ms = (time.perf_counter() - start_rerank_time) * 1000.0

    else:
        search_mode = "Adaptive (Hybrid only)"
        # Direct Hybrid Search (fast path)
        hybrid_res = hybrid_search(
            chunks=chunks,
            query=clean_query,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            alpha=alpha,
            top_k=top_k
        )
        for rank, res in enumerate(hybrid_res, start=1):
            item = dict(res)
            item["initial_hybrid_rank"] = rank
            item["reranker_score"] = None
            item["final_rank"] = rank
            final_results.append(item)

    total_time_ms = (time.perf_counter() - start_total_time) * 1000.0

    return {
        "results": final_results,
        "search_mode": search_mode,
        "reranking_used": rerank_decision,
        "decision_reason": decision_reason,
        "agreement_score": agreement_score,
        "query_features": query_features,
        "latency_ms": {
            "retrieval_ms": round(retrieval_time_ms, 2),
            "reranking_ms": round(reranking_time_ms, 2),
            "total_ms": round(total_time_ms, 2)
        }
    }
