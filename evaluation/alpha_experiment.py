import os
import sys
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.hybrid_search import hybrid_search
from evaluation.evaluate import precision_at_k, recall_at_k, reciprocal_rank


DEFAULT_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def run_alpha_sweep(
    chunks: list[str],
    dataset: list[dict],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    alphas: list[float] = None,
    k: int = 5
) -> dict:
    """
    Run Hybrid Search across a range of alpha weights and evaluate retrieval metrics.
    
    Parameters:
        chunks: List of text chunks
        dataset: Ground truth dataset containing queries and relevant_chunks
        model: SentenceTransformer model
        faiss_index: Precomputed FAISS index
        bm25_index: Precomputed BM25 index
        alphas: List of alpha values (defaults to 0.0 -> 1.0 with step 0.1)
        k: Top-K evaluation cutoff (default 5)
        
    Returns:
        dict: {
            "results": list of dicts with alpha, precision@k, recall@k, mrr,
            "best_alpha": float,
            "best_metrics": dict,
            "tie_breaking_info": str
        }
    """
    if alphas is None:
        alphas = DEFAULT_ALPHAS

    results = []

    for a in alphas:
        a_val = round(float(a), 2)
        precisions = []
        recalls = []
        mrrs = []

        for item in dataset:
            q = item["query"]
            rel = item.get("relevant_chunks", [])

            # Perform hybrid search with specific alpha
            hybrid_res = hybrid_search(
                chunks=chunks,
                query=q,
                model=model,
                faiss_index=faiss_index,
                bm25_index=bm25_index,
                alpha=a_val,
                top_k=k
            )
            retrieved_ids = [r["chunk_id"] for r in hybrid_res]

            precisions.append(precision_at_k(retrieved_ids, rel, k))
            recalls.append(recall_at_k(retrieved_ids, rel, k))
            mrrs.append(reciprocal_rank(retrieved_ids, rel))

        mean_p = float(np.mean(precisions)) if precisions else 0.0
        mean_r = float(np.mean(recalls)) if recalls else 0.0
        mean_mrr = float(np.mean(mrrs)) if mrrs else 0.0

        results.append({
            "Alpha": a_val,
            f"Precision@{k}": round(mean_p, 4),
            f"Recall@{k}": round(mean_r, 4),
            "MRR": round(mean_mrr, 4)
        })

    # Determine best alpha
    # Primary: MRR, Secondary: Recall@5, Tertiary: Precision@5
    best_entry = None
    tie_break_used = False

    for entry in results:
        if best_entry is None:
            best_entry = entry
            continue

        curr_mrr = entry["MRR"]
        best_mrr = best_entry["MRR"]

        if curr_mrr > best_mrr + 1e-6:
            best_entry = entry
        elif abs(curr_mrr - best_mrr) <= 1e-6:
            # Tie in MRR -> Compare Recall
            curr_rec = entry[f"Recall@{k}"]
            best_rec = best_entry[f"Recall@{k}"]
            if curr_rec > best_rec + 1e-6:
                best_entry = entry
                tie_break_used = True
            elif abs(curr_rec - best_rec) <= 1e-6:
                # Tie in Recall -> Compare Precision
                curr_prec = entry[f"Precision@{k}"]
                best_prec = best_entry[f"Precision@{k}"]
                if curr_prec > best_prec + 1e-6:
                    best_entry = entry
                    tie_break_used = True

    tie_info = "Tie-breaking applied (Recall@5 / Precision@5)" if tie_break_used else "Distinct highest MRR achieved"

    return {
        "results": results,
        "best_alpha": best_entry["Alpha"] if best_entry else 0.6,
        "best_metrics": best_entry if best_entry else {},
        "tie_breaking_info": tie_info,
        "k": k
    }


def format_alpha_results_table(alpha_output: dict) -> pd.DataFrame:
    """
    Format alpha sweep results into a clean Pandas DataFrame.
    """
    return pd.DataFrame(alpha_output["results"])
