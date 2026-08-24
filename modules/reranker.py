import logging
from typing import Optional, List, Dict, Any
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Module-level model cache to avoid reloading on repeated searches
_RERANKER_CACHE: Dict[str, CrossEncoder] = {}
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def load_reranker(model_name: str = DEFAULT_RERANKER_MODEL) -> CrossEncoder:
    """
    Load and cache the CrossEncoder reranker model.
    Reuses cached instance across queries for high performance.
    """
    global _RERANKER_CACHE
    if model_name not in _RERANKER_CACHE:
        logger.info(f"Loading CrossEncoder model: {model_name}")
        _RERANKER_CACHE[model_name] = CrossEncoder(model_name)
    return _RERANKER_CACHE[model_name]


def rerank_results(
    query: str,
    candidates: List[Dict[str, Any]],
    reranker_model: Optional[CrossEncoder] = None,
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Rerank a candidate pool of retrieved chunks using a Cross-Encoder model.
    
    Parameters:
        query (str): The search query.
        candidates (List[Dict[str, Any]]): Candidate chunks from hybrid search.
            Each dictionary should contain 'chunk_id', 'text', 'hybrid_score',
            'semantic_score', 'bm25_score', etc.
        reranker_model (CrossEncoder, optional): Preloaded CrossEncoder model.
        top_k (int): Number of top reranked results to return.
        
    Returns:
        List[Dict[str, Any]]: Reranked results with 'reranker_score', 'initial_hybrid_rank',
            and 'final_rank' preserved alongside all original scores.
    """
    if not candidates or not query or not query.strip():
        return []

    try:
        if reranker_model is None:
            reranker_model = load_reranker()

        # Build query-document pairs for candidate chunks
        pairs = [[query.strip(), cand["text"]] for cand in candidates]

        # Compute cross-encoder relevance scores
        raw_scores = reranker_model.predict(pairs)

        reranked_pool = []
        for idx, cand in enumerate(candidates):
            item = dict(cand)  # Shallow copy to preserve original dictionary
            item["initial_hybrid_rank"] = idx + 1
            item["reranker_score"] = float(raw_scores[idx])
            reranked_pool.append(item)

        # Sort by Cross-Encoder score descending
        reranked_pool.sort(key=lambda x: x["reranker_score"], reverse=True)

        # Assign final rank
        k = min(top_k, len(reranked_pool))
        final_results = reranked_pool[:k]
        for rank, res in enumerate(final_results, start=1):
            res["final_rank"] = rank

        return final_results

    except Exception as e:
        logger.error(f"Error during Cross-Encoder reranking: {str(e)}. Falling back to hybrid candidates.")
        # Safe fallback: return initial hybrid candidates with fallback ranks
        fallback_results = []
        for idx, cand in enumerate(candidates[:top_k], start=1):
            item = dict(cand)
            item["initial_hybrid_rank"] = idx
            item["reranker_score"] = float(item.get("hybrid_score", 0.0))
            item["final_rank"] = idx
            fallback_results.append(item)
        return fallback_results
