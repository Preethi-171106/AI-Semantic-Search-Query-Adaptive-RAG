"""
========================================================================================
AI Semantic Search Engine - Production Hybrid Search Module
========================================================================================
Author: AI Semantic Search Engineering Team
Module: modules/hybrid_search.py
Architecture: Convex Linear Combination (BM25 + FAISS Dense Embeddings)
Compatibility: Python 3.9+, Streamlit, NumPy, FAISS, Sentence-Transformers, Rank-BM25

----------------------------------------------------------------------------------------
RESEARCH CONTEXT & THEORETICAL FOUNDATION:
----------------------------------------------------------------------------------------
1. Complementary Retrieval Paradigm:
   - Lexical Search (BM25 Okapi; Robertson & Zaragoza, 2009):
     Excels at exact term matching, rare named entities, product IDs, acronyms, and
     specialized jargon, but suffers from term mismatch (vocabulary gap / synonymy).
   - Dense Semantic Retrieval (FAISS L2/Cosine; Karpukhin et al., 2020 / DPR):
     Projects queries and documents into latent dense vector spaces (BERT/MiniLM),
     capturing semantic intent and paraphrasing, but can hallucinate semantic closeness
     or struggle with precision on exact numeric tokens.
   - Hybrid Convex Combination (Cormack et al., 2009; Lin et al., 2021):
     Fuses calibrated lexical and dense signals to achieve state-of-the-art recall
     and mean reciprocal rank (MRR) across heterogeneous query distributions.

2. Score Calibration & Normalization:
   Because BM25 scores are unbounded $[0, \infty)$ and FAISS similarity metrics
   typically span $[0, 1]$ or distance transforms $1 / (1 + d)$, Min-Max normalization
   is strictly applied across candidate sets to project both distributions onto a
   commensurate scale $[0.0, 1.0]$ before fusion:
       $$S_{\text{norm}} = \frac{S - \min(S)}{\max(S) - \min(S) + \epsilon}$$

3. Hybrid Fusion Formulation:
       $$S_{\text{hybrid}} = \alpha \cdot S_{\text{dense}} + (1 - \alpha) \cdot S_{\text{bm25}}$$
   where $\alpha \in [0.0, 1.0]$ is the semantic balancing coefficient:
       - $\alpha = 0.0$: Pure lexical retrieval (BM25 only)
       - $\alpha = 1.0$: Pure dense semantic retrieval (FAISS only)
       - $\alpha \approx 0.5 - 0.7$: Balanced hybrid mode (recommended for technical corpora)
========================================================================================
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# Optional dependencies for end-to-end workflow compatibility
try:
    import faiss
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    from modules.bm25_search import create_bm25_index, get_bm25_scores
    from modules.semantic_search import get_semantic_all_scores
except ImportError:  # pragma: no cover
    faiss = None
    BM25Okapi = None
    SentenceTransformer = None
    create_bm25_index = None
    get_bm25_scores = None
    get_semantic_all_scores = None

logger = logging.getLogger(__name__)


# ======================================================================================
# 1. SCORE NORMALIZATION
# ======================================================================================

def normalize_scores(
    scores: Union[np.ndarray, Sequence[float], Sequence[int]],
    eps: float = 1e-9
) -> np.ndarray:
    """
    Min-Max normalize an array or list of numerical retrieval scores to the range [0.0, 1.0].

    Mathematical Formulation:
        S_norm = (S - min(S)) / (max(S) - min(S) + eps)   [when max(S) != min(S)]

    Research Note on Score Distribution Calibration:
        Raw BM25 scores follow an open-ended distribution depending on IDF and document
        length, whereas dense similarity scores typically occupy a bounded subspace.
        Min-max feature scaling aligns these disparate score distributions into a
        uniform interval [0, 1], guaranteeing fair multi-modal linear weighting.

    Edge Cases Handled:
        - None or empty sequence -> Returns empty float64 array.
        - Single element -> Returns array with 1.0 (if > 0) or 0.0 (if <= 0).
        - Uniform / Identical scores (max == min) -> Returns array of 1.0s (if max > 0) else 0.0s.
        - NaN / Inf values -> Replaces non-finite values with 0.0 / extreme bounds safely.
        - Non-numerical inputs -> Raises ValueError with informative guidance.

    Parameters:
        scores (Union[np.ndarray, Sequence[float], Sequence[int]]):
            Raw score array or list of floats/integers.
        eps (float, default=1e-9):
            Small numerical epsilon to prevent zero division.

    Returns:
        np.ndarray:
            1D NumPy array of normalized scores bounded in [0.0, 1.0].

    Raises:
        ValueError: If input contains invalid non-numeric structures.
    """
    if scores is None:
        return np.array([], dtype=float)

    try:
        arr = np.asarray(scores, dtype=float)
    except (ValueError, TypeError) as err:
        raise ValueError(f"normalize_scores expects numerical sequence, got invalid elements: {err}") from err

    # Flatten to 1D if necessary
    arr = arr.ravel()

    if arr.size == 0:
        return np.array([], dtype=float)

    # Sanitize non-finite values (NaN / +/-Inf)
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    # Single element handling
    if arr.size == 1:
        return np.array([1.0 if arr[0] > 0 else 0.0], dtype=float)

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))

    # Degenerate case: all scores are identical
    if np.isclose(max_val, min_val, atol=1e-12):
        if max_val > 0:
            return np.ones_like(arr, dtype=float)
        return np.zeros_like(arr, dtype=float)

    diff = max_val - min_val
    if diff <= 0:
        return np.zeros_like(arr, dtype=float)

    norm_arr = (arr - min_val) / diff
    # Clip numerical precision residuals into strict [0.0, 1.0]
    return np.clip(norm_arr, 0.0, 1.0)


# Backward-compatible alias for existing pipelines
min_max_normalize = normalize_scores


# ======================================================================================
# 2. HYBRID RESULT DATA STRUCTURE (Streamlit & Pipeline Compatible)
# ======================================================================================

class HybridSearchResult(list):
    """
    Production-grade container for Hybrid Search outputs.

    Design Features:
        - Inherits from `list`: Directly iterable, sliceable, and indexable as a ranked
          list of result dictionaries (e.g., `results[0]["chunk_id"]`), preserving 100%
          backward compatibility with evaluation suites and Streamlit UI loops.
        - Supports dictionary-like key access: `results["top_indices"]`, `results["final_scores"]`,
          `results["bm25_scores"]`, `results["dense_scores"]`, `results["hybrid_scores"]`.
        - Streamlit helpers: `.to_dataframe()`, `.to_dict()`.
    """

    def __init__(
        self,
        results_list: List[Dict[str, Any]],
        top_indices: List[int],
        final_scores: List[float],
        bm25_scores: List[float],
        dense_scores: List[float],
        hybrid_scores: List[float],
        raw_bm25_scores: Optional[List[float]] = None,
        raw_dense_scores: Optional[List[float]] = None,
        all_hybrid_scores: Optional[np.ndarray] = None,
        all_bm25_scores: Optional[np.ndarray] = None,
        all_dense_scores: Optional[np.ndarray] = None,
        alpha: float = 0.5,
    ) -> None:
        super().__init__(results_list)
        self._meta: Dict[str, Any] = {
            "top_indices": top_indices,
            "final_scores": final_scores,
            "bm25_scores": bm25_scores,
            "dense_scores": dense_scores,
            "hybrid_scores": hybrid_scores,
            "raw_bm25_scores": raw_bm25_scores or [],
            "raw_dense_scores": raw_dense_scores or [],
            "all_hybrid_scores": all_hybrid_scores,
            "all_bm25_scores": all_bm25_scores,
            "all_dense_scores": all_dense_scores,
            "alpha": alpha,
            "results": results_list,
        }

    # Attribute properties for direct dot-access
    @property
    def top_indices(self) -> List[int]:
        """Indices of the top-k retrieved documents."""
        return self._meta["top_indices"]

    @property
    def final_scores(self) -> List[float]:
        """Final fused hybrid scores for the top-k retrieved documents."""
        return self._meta["final_scores"]

    @property
    def bm25_scores(self) -> List[float]:
        """Individual normalized BM25 scores for the top-k retrieved documents."""
        return self._meta["bm25_scores"]

    @property
    def dense_scores(self) -> List[float]:
        """Individual normalized Dense/FAISS scores for the top-k retrieved documents."""
        return self._meta["dense_scores"]

    @property
    def hybrid_scores(self) -> List[float]:
        """Individual hybrid scores for the top-k retrieved documents (alias for final_scores)."""
        return self._meta["hybrid_scores"]

    @property
    def raw_bm25_scores(self) -> List[float]:
        """Raw unnormalized BM25 scores for the top-k retrieved documents."""
        return self._meta["raw_bm25_scores"]

    @property
    def raw_dense_scores(self) -> List[float]:
        """Raw unnormalized Dense scores for the top-k retrieved documents."""
        return self._meta["raw_dense_scores"]

    @property
    def all_hybrid_scores(self) -> Optional[np.ndarray]:
        """Complete array of hybrid scores across the entire corpus."""
        return self._meta["all_hybrid_scores"]

    @property
    def all_bm25_scores(self) -> Optional[np.ndarray]:
        """Complete array of normalized BM25 scores across the entire corpus."""
        return self._meta["all_bm25_scores"]

    @property
    def all_dense_scores(self) -> Optional[np.ndarray]:
        """Complete array of normalized dense scores across the entire corpus."""
        return self._meta["all_dense_scores"]

    @property
    def alpha(self) -> float:
        """The alpha weighting parameter utilized for fusion."""
        return self._meta["alpha"]

    def __getitem__(self, key: Any) -> Any:
        # If accessed by string key, return metadata field
        if isinstance(key, str):
            if key in self._meta:
                return self._meta[key]
            raise KeyError(f"Key '{key}' not found in HybridSearchResult. Available keys: {list(self._meta.keys())}")
        # Otherwise fallback to standard list indexing / slicing
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Dictionary-like safe get method."""
        return self._meta.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Export result metadata and records as a standard serializable Python dictionary."""
        return {
            "top_indices": self.top_indices,
            "final_scores": self.final_scores,
            "bm25_scores": self.bm25_scores,
            "dense_scores": self.dense_scores,
            "hybrid_scores": self.hybrid_scores,
            "raw_bm25_scores": self.raw_bm25_scores,
            "raw_dense_scores": self.raw_dense_scores,
            "alpha": self.alpha,
            "results": list(self),
        }

    def to_dataframe(self) -> Any:
        """
        Convert top-k results into a Pandas DataFrame for Streamlit rendering.
        Compatible with `st.dataframe()` and `st.table()`.
        """
        try:
            import pandas as pd
            return pd.DataFrame(list(self))
        except ImportError:  # pragma: no cover
            return list(self)


# ======================================================================================
# 3. CORE HYBRID SEARCH FUNCTION
# ======================================================================================

def hybrid_search(
    *args: Any,
    bm25_scores: Optional[Union[np.ndarray, Sequence[float]]] = None,
    dense_scores: Optional[Union[np.ndarray, Sequence[float]]] = None,
    faiss_scores: Optional[Union[np.ndarray, Sequence[float]]] = None,
    chunks: Optional[List[str]] = None,
    query: Optional[str] = None,
    model: Optional[Any] = None,
    faiss_index: Optional[Any] = None,
    bm25_index: Optional[Any] = None,
    alpha: float = 0.6,
    top_k: int = 5,
    normalize: bool = True,
    **kwargs: Any
) -> HybridSearchResult:
    """
    Execute Hybrid Search by fusing BM25 lexical scores and FAISS dense semantic scores.

    ====================================================================================
    MATHEMATICAL FORMULA:
    ====================================================================================
        S_hybrid = alpha * DenseScore + (1 - alpha) * BM25Score

        Where:
        - DenseScore: Min-max normalized dense semantic vector similarity score in [0, 1]
        - BM25Score:  Min-max normalized lexical keyword matching score in [0, 1]
        - alpha:      Weight parameter in [0.0, 1.0] (0 = BM25 only, 1 = Dense only)

    ====================================================================================
    INPUT MODES SUPPORTED:
    ====================================================================================
    1. Direct Score Mode (Modular / Pure Fusion):
       Pass precomputed `bm25_scores` and `dense_scores` (or `faiss_scores`):
       >>> results = hybrid_search(bm25_scores=[1.2, 5.4], dense_scores=[0.8, 0.2], alpha=0.5, top_k=2)
       >>> top_k_indices = results["top_indices"]
       >>> final_scores = results["final_scores"]

    2. End-to-End Pipeline Mode (Streamlit / Application Integration):
       Pass documents `chunks`, search `query`, `model`, `faiss_index`, and `bm25_index`:
       >>> results = hybrid_search(chunks, query, model, faiss_index, bm25_index, alpha=0.6, top_k=5)
       >>> for r in results:
       >>>     print(r["chunk_id"], r["text"], r["hybrid_score"])

    ====================================================================================
    RETURN VALUES (HybridSearchResult):
    ====================================================================================
    Returns a production-grade `HybridSearchResult` object that acts simultaneously as:
    - A ranked list of dicts: `[{"rank": 1, "chunk_id": ..., "text": ..., "hybrid_score": ..., "bm25_score": ..., "dense_score": ...}, ...]`
    - A dictionary accessible by key: `results["top_indices"]`, `results["final_scores"]`, `results["bm25_scores"]`, `results["dense_scores"]`, `results["hybrid_scores"]`
    - A dot-accessible object: `results.top_indices`, `results.final_scores`, etc.

    Parameters:
        *args: Positional arguments supporting flexible calling conventions.
        bm25_scores (np.ndarray | list[float], optional): Raw or precomputed BM25 scores.
        dense_scores (np.ndarray | list[float], optional): Raw or precomputed dense/FAISS similarity scores.
        faiss_scores (np.ndarray | list[float], optional): Alias for dense_scores.
        chunks (list[str], optional): Document corpus text chunks.
        query (str, optional): User search query string.
        model (SentenceTransformer, optional): Embedding model for dense retrieval.
        faiss_index (faiss.IndexFlatL2, optional): Precomputed FAISS index.
        bm25_index (BM25Okapi, optional): Precomputed BM25 index.
        alpha (float, default=0.6): Fusion weight for semantic score [0.0, 1.0].
        top_k (int, default=5): Number of top results to retrieve.
        normalize (bool, default=True): Whether to apply min-max normalization before fusion.

    Returns:
        HybridSearchResult: Structured ranked hybrid retrieval results.

    Raises:
        ValueError: If input score dimensions mismatch or parameters are invalid.
    """
    # ----------------------------------------------------------------------------------
    # Step 1: Parse and Disambiguate Positional / Keyword Arguments
    # ----------------------------------------------------------------------------------
    # Case A: Positional end-to-end call: (chunks, query, model, faiss_index, bm25_index, [alpha], [top_k])
    if len(args) >= 2 and isinstance(args[0], list) and isinstance(args[1], str):
        chunks = args[0]
        query = args[1]
        if len(args) > 2:
            model = args[2]
        if len(args) > 3:
            faiss_index = args[3]
        if len(args) > 4:
            bm25_index = args[4]
        if len(args) > 5:
            alpha = args[5]
        if len(args) > 6:
            top_k = args[6]

    # Case B: Positional score fusion call: (bm25_scores, dense_scores, [alpha], [top_k])
    elif len(args) >= 2 and not isinstance(args[1], str):
        bm25_scores = args[0]
        dense_scores = args[1]
        if len(args) > 2:
            alpha = args[2]
        if len(args) > 3:
            top_k = args[3]

    # Handle alias faiss_scores
    if dense_scores is None and faiss_scores is not None:
        dense_scores = faiss_scores

    # ----------------------------------------------------------------------------------
    # Step 2: Validate Alpha Parameter
    # ----------------------------------------------------------------------------------
    try:
        alpha_val = float(alpha)
    except (TypeError, ValueError) as err:
        raise ValueError(f"Parameter 'alpha' must be a float, got {alpha}: {err}") from err

    # Research Comment: We enforce bounds [0.0, 1.0] for the convex combination
    alpha_clamped = max(0.0, min(1.0, alpha_val))
    if alpha_val != alpha_clamped:
        logger.warning(
            "Parameter alpha=%.3f out of range [0.0, 1.0]. Clamped to %.3f.",
            alpha_val,
            alpha_clamped
        )

    # ----------------------------------------------------------------------------------
    # Step 3: Extract Scores if in End-to-End Pipeline Mode
    # ----------------------------------------------------------------------------------
    if bm25_scores is None or dense_scores is None:
        if chunks is None or query is None:
            # Return graceful empty result container
            return HybridSearchResult(
                results_list=[],
                top_indices=[],
                final_scores=[],
                bm25_scores=[],
                dense_scores=[],
                hybrid_scores=[],
                alpha=alpha_clamped
            )

        if not chunks or not query.strip():
            return HybridSearchResult(
                results_list=[],
                top_indices=[],
                final_scores=[],
                bm25_scores=[],
                dense_scores=[],
                hybrid_scores=[],
                alpha=alpha_clamped
            )

        num_chunks = len(chunks)

        # Build or retrieve BM25 index
        if bm25_index is None and create_bm25_index is not None:
            bm25_index = create_bm25_index(chunks)

        # Calculate raw BM25 scores
        if get_bm25_scores is not None and bm25_index is not None:
            raw_bm25 = get_bm25_scores(bm25_index, query)
        else:
            raw_bm25 = np.zeros(num_chunks, dtype=float)

        # Calculate raw semantic scores
        if get_semantic_all_scores is not None and model is not None and faiss_index is not None:
            raw_dense = get_semantic_all_scores(model, faiss_index, query, num_chunks)
        else:
            raw_dense = np.zeros(num_chunks, dtype=float)
    else:
        # Convert provided score inputs to numpy arrays
        try:
            raw_bm25 = np.asarray(bm25_scores, dtype=float).ravel()
            raw_dense = np.asarray(dense_scores, dtype=float).ravel()
        except (ValueError, TypeError) as err:
            raise ValueError(f"Invalid non-numeric score arrays provided to hybrid_search: {err}") from err

    # ----------------------------------------------------------------------------------
    # Step 4: Validate Dimension Consistency
    # ----------------------------------------------------------------------------------
    if raw_bm25.shape != raw_dense.shape:
        raise ValueError(
            f"Dimension mismatch between BM25 scores ({raw_bm25.shape}) and "
            f"Dense scores ({raw_dense.shape}). Both score arrays must have identical length."
        )

    num_items = len(raw_bm25)
    if num_items == 0:
        return HybridSearchResult(
            results_list=[],
            top_indices=[],
            final_scores=[],
            bm25_scores=[],
            dense_scores=[],
            hybrid_scores=[],
            alpha=alpha_clamped
        )

    # ----------------------------------------------------------------------------------
    # Step 5: Score Normalization (Min-Max Calibration)
    # ----------------------------------------------------------------------------------
    if normalize:
        norm_bm25 = normalize_scores(raw_bm25)
        norm_dense = normalize_scores(raw_dense)
    else:
        norm_bm25 = raw_bm25
        norm_dense = raw_dense

    # ----------------------------------------------------------------------------------
    # Step 6: Convex Linear Fusion Formula
    # Formula: S_hybrid = alpha * DenseScore + (1 - alpha) * BM25Score
    # ----------------------------------------------------------------------------------
    hybrid_scores_arr = (alpha_clamped * norm_dense) + ((1.0 - alpha_clamped) * norm_bm25)

    # ----------------------------------------------------------------------------------
    # Step 7: Top-k Ranking & Selection
    # ----------------------------------------------------------------------------------
    k = max(1, min(int(top_k), num_items)) if top_k is not None else num_items

    # Sort descending by hybrid score (using stable mergesort for deterministic ranking)
    sorted_indices = np.argsort(-hybrid_scores_arr, kind="mergesort")
    top_indices_list = sorted_indices[:k].tolist()

    top_final_scores = [float(hybrid_scores_arr[i]) for i in top_indices_list]
    top_bm25_scores = [float(norm_bm25[i]) for i in top_indices_list]
    top_dense_scores = [float(norm_dense[i]) for i in top_indices_list]
    top_raw_bm25 = [float(raw_bm25[i]) for i in top_indices_list]
    top_raw_dense = [float(raw_dense[i]) for i in top_indices_list]

    # ----------------------------------------------------------------------------------
    # Step 8: Assemble Rich Ranked Output Dictionaries
    # ----------------------------------------------------------------------------------
    results_list: List[Dict[str, Any]] = []
    for rank_idx, doc_id in enumerate(top_indices_list):
        chunk_text = chunks[doc_id] if (chunks is not None and doc_id < len(chunks)) else f"Document #{doc_id}"
        item: Dict[str, Any] = {
            "rank": rank_idx + 1,
            "chunk_id": int(doc_id),
            "text": chunk_text,
            "hybrid_score": float(hybrid_scores_arr[doc_id]),
            "final_score": float(hybrid_scores_arr[doc_id]),
            "bm25_score": float(norm_bm25[doc_id]),
            "dense_score": float(norm_dense[doc_id]),
            "semantic_score": float(norm_dense[doc_id]),  # Backward compatibility alias
            "raw_bm25": float(raw_bm25[doc_id]),
            "raw_dense": float(raw_dense[doc_id]),
            "raw_semantic": float(raw_dense[doc_id]),      # Backward compatibility alias
        }
        results_list.append(item)

    return HybridSearchResult(
        results_list=results_list,
        top_indices=top_indices_list,
        final_scores=top_final_scores,
        bm25_scores=top_bm25_scores,
        dense_scores=top_dense_scores,
        hybrid_scores=top_final_scores,
        raw_bm25_scores=top_raw_bm25,
        raw_dense_scores=top_raw_dense,
        all_hybrid_scores=hybrid_scores_arr,
        all_bm25_scores=norm_bm25,
        all_dense_scores=norm_dense,
        alpha=alpha_clamped
    )


# ======================================================================================
# 4. RESEARCH ABLATION & BREAKDOWN ANALYSIS
# ======================================================================================

def get_search_breakdown(
    chunks: List[str],
    query: str,
    model: Any,
    faiss_index: Any,
    bm25_index: Any,
    alpha: float = 0.6,
    top_k: int = 5
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Retrieve separate isolated rankings for BM25, Semantic (FAISS), and Hybrid search.

    Research Context:
        Ablation analysis provides empirical verification of hybrid search improvements
        over standalone lexical and dense baselines, as required for IEEE publication
        tables and Streamlit interactive diagnostic comparisons.

    Parameters:
        chunks (List[str]): Document text chunks.
        query (str): Search query string.
        model (SentenceTransformer): Vector embedding model.
        faiss_index (faiss.IndexFlatL2): Precomputed FAISS index.
        bm25_index (BM25Okapi): Precomputed BM25 index.
        alpha (float, default=0.6): Semantic balance parameter.
        top_k (int, default=5): Number of top results to extract for each modality.

    Returns:
        Dict[str, List[Dict[str, Any]]]: Dictionary containing:
            - 'bm25': Top-k ranked results using isolated BM25 scoring
            - 'semantic': Top-k ranked results using isolated FAISS dense scoring
            - 'hybrid': Top-k ranked results using convex combination hybrid fusion
    """
    if not chunks or not query or not query.strip():
        return {"bm25": [], "semantic": [], "hybrid": []}

    num_chunks = len(chunks)
    if bm25_index is None and create_bm25_index is not None:
        bm25_index = create_bm25_index(chunks)

    # Compute raw scores
    raw_bm25 = get_bm25_scores(bm25_index, query) if get_bm25_scores else np.zeros(num_chunks)
    raw_semantic = get_semantic_all_scores(model, faiss_index, query, num_chunks) if get_semantic_all_scores else np.zeros(num_chunks)

    # Min-max normalization
    norm_bm25 = normalize_scores(raw_bm25)
    norm_semantic = normalize_scores(raw_semantic)

    # Hybrid fusion
    alpha_clamped = max(0.0, min(1.0, float(alpha)))
    hybrid_arr = (alpha_clamped * norm_semantic) + ((1.0 - alpha_clamped) * norm_bm25)

    k = min(top_k, num_chunks)

    # 1. BM25 Ranked
    bm25_indices = np.argsort(-raw_bm25, kind="mergesort")[:k]
    bm25_ranked = [
        {
            "rank": rank + 1,
            "chunk_id": int(idx),
            "text": chunks[idx],
            "score": float(norm_bm25[idx]),
            "raw_score": float(raw_bm25[idx]),
        }
        for rank, idx in enumerate(bm25_indices)
    ]

    # 2. Semantic Ranked
    semantic_indices = np.argsort(-raw_semantic, kind="mergesort")[:k]
    semantic_ranked = [
        {
            "rank": rank + 1,
            "chunk_id": int(idx),
            "text": chunks[idx],
            "score": float(norm_semantic[idx]),
            "raw_score": float(raw_semantic[idx]),
        }
        for rank, idx in enumerate(semantic_indices)
    ]

    # 3. Hybrid Ranked
    hybrid_indices = np.argsort(-hybrid_arr, kind="mergesort")[:k]
    hybrid_ranked = [
        {
            "rank": rank + 1,
            "chunk_id": int(idx),
            "text": chunks[idx],
            "hybrid_score": float(hybrid_arr[idx]),
            "semantic_score": float(norm_semantic[idx]),
            "bm25_score": float(norm_bm25[idx]),
            "raw_bm25": float(raw_bm25[idx]),
            "raw_semantic": float(raw_semantic[idx]),
        }
        for rank, idx in enumerate(hybrid_indices)
    ]

    return {
        "bm25": bm25_ranked,
        "semantic": semantic_ranked,
        "hybrid": hybrid_ranked,
    }
