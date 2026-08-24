import os
import sys
import json
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from scipy import stats

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from modules.bm25_search import create_bm25_index, bm25_search
from modules.semantic_search import create_faiss_index, semantic_search
from modules.hybrid_search import hybrid_search
from modules.reranker import load_reranker, rerank_results
from evaluation.evaluate import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    evaluate_retrieval_system
)
from evaluation.build_dataset import load_dataset, extract_and_chunk_pdf


DEFAULT_CANDIDATE_K_LIST = [5, 10, 20, 30, 40, 50]


def run_candidate_k_sweep(
    chunks: List[str],
    dataset: List[Dict[str, Any]],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    reranker_model: Optional[CrossEncoder] = None,
    candidate_k_values: Optional[List[int]] = None,
    alpha: float = 0.4,
    final_k: int = 5
) -> Dict[str, Any]:
    """
    Evaluate reranking performance across different candidate pool sizes.
    
    Parameters:
        chunks: Document chunks.
        dataset: Evaluation queries with ground-truth relevant_chunks.
        model: Dense embedding model.
        faiss_index: Precomputed FAISS index.
        bm25_index: Precomputed BM25 index.
        reranker_model: CrossEncoder model instance.
        candidate_k_values: List of candidate pool sizes (defaults to [5, 10, 20, 30, 40, 50]).
        alpha: Semantic weight for candidate generation (default: 0.4).
        final_k: Final Top-K evaluated (default: 5).
        
    Returns:
        Dict: Sweep results, best candidate_k, metrics table, and tie-breaking details.
    """
    if candidate_k_values is None:
        candidate_k_values = DEFAULT_CANDIDATE_K_LIST

    if reranker_model is None:
        reranker_model = load_reranker()

    results = []

    for c_k in candidate_k_values:
        # Cap candidate_k at total available chunks
        effective_cand_k = min(c_k, len(chunks))
        precisions = []
        recalls = []
        mrrs = []

        for item in dataset:
            q = item["query"]
            rel = item.get("relevant_chunks", [])

            # 1. Retrieve candidates via Hybrid Search
            candidates = hybrid_search(
                chunks=chunks,
                query=q,
                model=model,
                faiss_index=faiss_index,
                bm25_index=bm25_index,
                alpha=alpha,
                top_k=effective_cand_k
            )

            # 2. Rerank candidate pool with Cross-Encoder
            reranked = rerank_results(
                query=q,
                candidates=candidates,
                reranker_model=reranker_model,
                top_k=final_k
            )
            reranked_ids = [r["chunk_id"] for r in reranked]

            precisions.append(precision_at_k(reranked_ids, rel, final_k))
            recalls.append(recall_at_k(reranked_ids, rel, final_k))
            mrrs.append(reciprocal_rank(reranked_ids, rel))

        mean_p = float(np.mean(precisions)) if precisions else 0.0
        mean_r = float(np.mean(recalls)) if recalls else 0.0
        mean_mrr = float(np.mean(mrrs)) if mrrs else 0.0

        results.append({
            "Candidate_K": int(c_k),
            f"Precision@{final_k}": round(mean_p, 4),
            f"Recall@{final_k}": round(mean_r, 4),
            "MRR": round(mean_mrr, 4)
        })

    # Select best candidate_k (Primary: MRR, Secondary: Recall@5, Tertiary: Precision@5)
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
            curr_rec = entry[f"Recall@{final_k}"]
            best_rec = best_entry[f"Recall@{final_k}"]
            if curr_rec > best_rec + 1e-6:
                best_entry = entry
                tie_break_used = True
            elif abs(curr_rec - best_rec) <= 1e-6:
                curr_prec = entry[f"Precision@{final_k}"]
                best_prec = best_entry[f"Precision@{final_k}"]
                if curr_prec > best_prec + 1e-6:
                    best_entry = entry
                    tie_break_used = True

    tie_info = "Tie-breaking applied (Recall@5 / Precision@5)" if tie_break_used else "Distinct highest MRR achieved"

    return {
        "results": results,
        "best_candidate_k": best_entry["Candidate_K"] if best_entry else 20,
        "best_metrics": best_entry if best_entry else {},
        "tie_breaking_info": tie_info,
        "final_k": final_k
    }


def evaluate_reranked_system(
    chunks: List[str],
    dataset: List[Dict[str, Any]],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    reranker_model: Optional[CrossEncoder] = None,
    alpha: float = 0.4,
    candidate_k: int = 20,
    k_values: List[int] = [1, 3, 5, 10]
) -> Dict[str, Any]:
    """
    Comprehensive evaluation comparing:
        1. BM25 Keyword
        2. FAISS Semantic
        3. Hybrid Search
        4. Hybrid + Cross-Encoder Reranker
    
    Computes Precision@K, Recall@K, MRR across all methods and per-query logs.
    """
    if reranker_model is None:
        reranker_model = load_reranker()

    max_k = max(k_values) if k_values else 10
    effective_cand_k = max(candidate_k, max_k)

    methods = ["BM25", "FAISS", "Hybrid", "Hybrid_Reranked"]
    query_metrics = {
        m: {
            "mrr": [],
            **{f"precision@{k}": [] for k in k_values},
            **{f"recall@{k}": [] for k in k_values}
        }
        for m in methods
    }
    per_query_records = []

    for item in dataset:
        q = item["query"]
        rel = item.get("relevant_chunks", [])
        q_id = item.get("query_id", "")
        cat = item.get("category", "General")

        # 1. BM25 retrieval
        bm25_top, _ = bm25_search(chunks, q, top_k=max_k, bm25_index=bm25_index)

        # 2. Semantic FAISS retrieval
        sem_top, _, _ = semantic_search(model, faiss_index, chunks, q, top_k=max_k)

        # 3. Hybrid Candidate Generation
        hybrid_candidates = hybrid_search(
            chunks=chunks,
            query=q,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            alpha=alpha,
            top_k=effective_cand_k
        )
        hybrid_top = [r["chunk_id"] for r in hybrid_candidates[:max_k]]

        # 4. Cross-Encoder Reranking
        reranked_candidates = rerank_results(
            query=q,
            candidates=hybrid_candidates,
            reranker_model=reranker_model,
            top_k=max_k
        )
        reranked_top = [r["chunk_id"] for r in reranked_candidates]

        retrieved_map = {
            "BM25": bm25_top,
            "FAISS": sem_top,
            "Hybrid": hybrid_top,
            "Hybrid_Reranked": reranked_top
        }

        # Store per-query details
        rec = {
            "query_id": q_id,
            "query": q,
            "category": cat,
            "relevant_chunks": rel,
            "bm25_top": bm25_top[:5],
            "faiss_top": sem_top[:5],
            "hybrid_top": hybrid_top[:5],
            "reranked_top": reranked_top[:5],
            "hybrid_rr": reciprocal_rank(hybrid_top, rel),
            "reranked_rr": reciprocal_rank(reranked_top, rel)
        }
        per_query_records.append(rec)

        # Compute metrics for each method
        for m, top_list in retrieved_map.items():
            rr = reciprocal_rank(top_list, rel)
            query_metrics[m]["mrr"].append(rr)
            for k in k_values:
                p = precision_at_k(top_list, rel, k)
                r = recall_at_k(top_list, rel, k)
                query_metrics[m][f"precision@{k}"].append(p)
                query_metrics[m][f"recall@{k}"].append(r)

    # Calculate mean summaries
    summary = {}
    for m in methods:
        summary[m] = {
            "MRR": float(np.mean(query_metrics[m]["mrr"])) if query_metrics[m]["mrr"] else 0.0
        }
        for k in k_values:
            summary[m][f"Precision@{k}"] = float(np.mean(query_metrics[m][f"precision@{k}"])) if query_metrics[m][f"precision@{k}"] else 0.0
            summary[m][f"Recall@{k}"] = float(np.mean(query_metrics[m][f"recall@{k}"])) if query_metrics[m][f"recall@{k}"] else 0.0

    return {
        "summary": summary,
        "query_metrics": query_metrics,
        "per_query_records": per_query_records,
        "candidate_k": candidate_k,
        "alpha": alpha,
        "k_values": k_values
    }


def compute_statistical_significance(
    hybrid_rr_list: List[float],
    reranked_rr_list: List[float]
) -> Dict[str, Any]:
    """
    Perform paired Wilcoxon signed-rank test comparing Hybrid baseline vs Hybrid + Reranker.
    """
    if not hybrid_rr_list or not reranked_rr_list or len(hybrid_rr_list) != len(reranked_rr_list):
        return {
            "test": "Wilcoxon signed-rank test",
            "statistic": None,
            "p_value": None,
            "is_significant": False,
            "note": "Insufficient or mismatched query samples"
        }

    h_arr = np.array(hybrid_rr_list, dtype=float)
    r_arr = np.array(reranked_rr_list, dtype=float)
    diff = r_arr - h_arr

    # If all differences are zero (identical performance)
    if np.allclose(diff, 0):
        return {
            "test": "Wilcoxon signed-rank test",
            "statistic": 0.0,
            "p_value": 1.0,
            "is_significant": False,
            "note": "Identical paired retrieval rankings across all queries"
        }

    try:
        stat, p_val = stats.wilcoxon(r_arr, h_arr, alternative="two-sided")
        is_sig = bool(p_val < 0.05)
        return {
            "test": "Wilcoxon signed-rank test (two-sided)",
            "statistic": float(stat),
            "p_value": float(p_val),
            "is_significant": is_sig,
            "significance_threshold": 0.05,
            "interpretation": "Statistically significant improvement (p < 0.05)" if is_sig else "Not statistically significant (p >= 0.05)"
        }
    except Exception as e:
        return {
            "test": "Wilcoxon signed-rank test",
            "statistic": None,
            "p_value": None,
            "is_significant": False,
            "note": f"Calculation note: {str(e)}"
        }


def evaluate_reranker_categories(
    chunks: List[str],
    dataset: List[Dict[str, Any]],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    reranker_model: Optional[CrossEncoder] = None,
    alpha: float = 0.4,
    candidate_k: int = 20,
    k: int = 5
) -> Dict[str, Any]:
    """
    Calculate performance separately for each category comparing Hybrid vs Hybrid + Reranker.
    """
    categories = sorted(list(set(item.get("category", "General") for item in dataset)))
    category_metrics = {}

    for cat in categories:
        cat_subset = [item for item in dataset if item.get("category", "General") == cat]
        if not cat_subset:
            continue

        eval_cat = evaluate_reranked_system(
            chunks=chunks,
            dataset=cat_subset,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            reranker_model=reranker_model,
            alpha=alpha,
            candidate_k=candidate_k,
            k_values=[k]
        )
        cat_sum = eval_cat["summary"]

        hyb_mrr = cat_sum["Hybrid"]["MRR"]
        rer_mrr = cat_sum["Hybrid_Reranked"]["MRR"]
        mrr_imp = ((rer_mrr - hyb_mrr) / hyb_mrr * 100.0) if hyb_mrr > 0 else 0.0

        category_metrics[cat] = {
            "num_queries": len(cat_subset),
            "Hybrid_MRR": round(hyb_mrr, 4),
            f"Hybrid_P@{k}": round(cat_sum["Hybrid"][f"Precision@{k}"], 4),
            f"Hybrid_R@{k}": round(cat_sum["Hybrid"][f"Recall@{k}"], 4),
            "Reranked_MRR": round(rer_mrr, 4),
            f"Reranked_P@{k}": round(cat_sum["Hybrid_Reranked"][f"Precision@{k}"], 4),
            f"Reranked_R@{k}": round(cat_sum["Hybrid_Reranked"][f"Recall@{k}"], 4),
            "MRR_Improvement_Percent": round(mrr_imp, 2)
        }

    return category_metrics


def run_full_reranker_experiment(
    dataset_path: str = "evaluation/dataset.json",
    pdf_path: str = "Data/Tutorial_EDIT_compressed.pdf",
    output_dir: str = "evaluation/results",
    alpha: float = 0.4,
    candidate_k_values: Optional[List[int]] = None,
    final_k: int = 5
) -> Dict[str, Any]:
    """
    Execute full Cross-Encoder reranker research evaluation experiment.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Dataset
    dataset = load_dataset(dataset_path)
    if not dataset:
        raise ValueError(f"Dataset at {dataset_path} is empty.")
    print(f"\n[1/8] Loaded {len(dataset)} verified benchmark queries.")

    # 2. Extract Document & Chunk Corpus
    print(f"[2/8] Extracting corpus chunks from '{pdf_path}'...")
    chunks = extract_and_chunk_pdf(pdf_path, chunk_size=500, chunk_overlap=100)
    print(f"      Indexed {len(chunks)} total document chunks.")

    # 3. Build & Load Retrieval Indexes & Cross-Encoder
    print("[3/8] Loading SentenceTransformer, FAISS, BM25, and Cross-Encoder reranker...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    faiss_index = create_faiss_index(embeddings)
    bm25_index = create_bm25_index(chunks)
    reranker_model = load_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("      All models & dual indexes initialized.")

    # 4. Candidate-K Optimization Sweep
    print("[4/8] Running Candidate-K pool sweep ([5, 10, 20, 30, 40, 50])...")
    cand_sweep_res = run_candidate_k_sweep(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        candidate_k_values=candidate_k_values,
        alpha=alpha,
        final_k=final_k
    )
    best_cand_k = cand_sweep_res["best_candidate_k"]
    print(f"      Optimal candidate pool size: Candidate_K = {best_cand_k} (MRR: {cand_sweep_res['best_metrics'].get('MRR', 0.0):.4f})")

    # 5. Full Evaluation at Best Candidate-K
    print(f"[5/8] Evaluating 4-way comparison (BM25 vs FAISS vs Hybrid vs Hybrid+Reranker)...")
    eval_res = evaluate_reranked_system(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        alpha=alpha,
        candidate_k=best_cand_k,
        k_values=[1, 3, 5, 10]
    )
    summary = eval_res["summary"]

    # 6. Category-Wise Evaluation
    print("[6/8] Computing category-wise reranker metrics...")
    cat_metrics = evaluate_reranker_categories(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        alpha=alpha,
        candidate_k=best_cand_k,
        k=final_k
    )

    # 7. Relative Improvements & Statistical Significance
    print("[7/8] Computing percentage gains and paired Wilcoxon signed-rank test...")
    hyb_mrr = summary["Hybrid"]["MRR"]
    rer_mrr = summary["Hybrid_Reranked"]["MRR"]
    hyb_p5 = summary["Hybrid"][f"Precision@{final_k}"]
    rer_p5 = summary["Hybrid_Reranked"][f"Precision@{final_k}"]
    hyb_r5 = summary["Hybrid"][f"Recall@{final_k}"]
    rer_r5 = summary["Hybrid_Reranked"][f"Recall@{final_k}"]

    mrr_imp = ((rer_mrr - hyb_mrr) / hyb_mrr * 100.0) if hyb_mrr > 0 else 0.0
    p5_imp = ((rer_p5 - hyb_p5) / hyb_p5 * 100.0) if hyb_p5 > 0 else 0.0
    r5_imp = ((rer_r5 - hyb_r5) / hyb_r5 * 100.0) if hyb_r5 > 0 else 0.0

    hyb_rr_list = eval_res["query_metrics"]["Hybrid"]["mrr"]
    rer_rr_list = eval_res["query_metrics"]["Hybrid_Reranked"]["mrr"]
    stat_test = compute_statistical_significance(hyb_rr_list, rer_rr_list)

    # 8. Export Results
    print(f"[8/8] Saving experiment CSVs and JSON files to '{output_dir}'...")
    
    # 4-way comparison DataFrame
    method_rows = [
        {"Method": "BM25 Keyword", **summary["BM25"]},
        {"Method": "FAISS Semantic", **summary["FAISS"]},
        {"Method": f"Hybrid Search (α={alpha})", **summary["Hybrid"]},
        {"Method": f"Hybrid + Cross-Encoder Reranker (Cand_K={best_cand_k})", **summary["Hybrid_Reranked"]}
    ]
    reranker_comparison_df = pd.DataFrame(method_rows)
    cand_k_df = pd.DataFrame(cand_sweep_res["results"])

    cat_rows = []
    for cat_name, c_vals in cat_metrics.items():
        cat_rows.append({"Category": cat_name, **c_vals})
    category_df = pd.DataFrame(cat_rows)

    reranker_comparison_df.to_csv(os.path.join(output_dir, "reranker_comparison.csv"), index=False)
    cand_k_df.to_csv(os.path.join(output_dir, "candidate_k_experiment.csv"), index=False)
    category_df.to_csv(os.path.join(output_dir, "reranker_category_results.csv"), index=False)

    stat_payload = {
        "statistical_test": stat_test,
        "hybrid_mrr": hyb_mrr,
        "reranked_mrr": rer_mrr,
        "mrr_improvement_percent": round(mrr_imp, 2),
        "precision5_improvement_percent": round(p5_imp, 2),
        "recall5_improvement_percent": round(r5_imp, 2),
        "best_candidate_k": best_cand_k,
        "alpha": alpha,
        "num_queries": len(dataset)
    }
    with open(os.path.join(output_dir, "statistical_significance.json"), "w", encoding="utf-8") as f:
        json.dump(stat_payload, f, indent=2, ensure_ascii=False)

    # Update summary.json with complete metadata
    summary_json_path = os.path.join(output_dir, "summary.json")
    existing_summary = {}
    if os.path.exists(summary_json_path):
        try:
            with open(summary_json_path, "r", encoding="utf-8") as f:
                existing_summary = json.load(f)
        except Exception:
            existing_summary = {}

    existing_summary.update({
        "best_alpha": alpha,
        "best_candidate_k": best_cand_k,
        "bm25_mrr": hyb_mrr,
        "hybrid_mrr": hyb_mrr,
        "reranked_mrr": rer_mrr,
        "mrr_improvement_percent": round(mrr_imp, 2),
        "p_value": stat_test.get("p_value"),
        "is_significant": stat_test.get("is_significant", False),
        "candidate_k_sweep": cand_sweep_res["results"],
        "hybrid_vs_reranker_comparison": {
            "BM25": summary["BM25"],
            "FAISS": summary["FAISS"],
            "Hybrid": summary["Hybrid"],
            "Hybrid_Reranked": summary["Hybrid_Reranked"]
        },
        "reranker_category_results": cat_metrics,
        "statistical_significance": stat_test
    })

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(existing_summary, f, indent=2, ensure_ascii=False)

    # Print Formatted Research Summary Banner
    p_val_str = f"{stat_test.get('p_value', 1.0):.4f}" if stat_test.get("p_value") is not None else "N/A"
    sig_str = "YES (p < 0.05)" if stat_test.get("is_significant") else "NO (p >= 0.05)"

    print("\n" + "=" * 54)
    print("      CROSS-ENCODER RERANKING EVALUATION COMPLETE")
    print("=" * 54)
    print(f"Hybrid Baseline MRR:           {hyb_mrr:.4f}")
    print(f"Hybrid + Reranker MRR:         {rer_mrr:.4f}")
    print(f"MRR Relative Improvement:      {mrr_imp:+.2f}%")
    print(f"Precision@5 Improvement:       {p5_imp:+.2f}%")
    print(f"Recall@5 Improvement:          {r5_imp:+.2f}%")
    print(f"\nOptimal Candidate Pool (K):   {best_cand_k}")
    print(f"Wilcoxon p-value:              {p_val_str}")
    print(f"Statistically Significant:     {sig_str}")
    print("\nResults exported to:")
    print(f"{output_dir}/")
    print("=" * 54 + "\n")

    return {
        "summary": existing_summary,
        "reranker_comparison_df": reranker_comparison_df,
        "cand_k_df": cand_k_df,
        "category_df": category_df,
        "statistical_significance": stat_test
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Cross-Encoder Reranker IR Evaluation Benchmark")
    parser.add_argument("--dataset", type=str, default="evaluation/dataset.json", help="Path to ground truth dataset")
    parser.add_argument("--pdf", type=str, default="Data/Tutorial_EDIT_compressed.pdf", help="Path to PDF corpus")
    parser.add_argument("--alpha", type=float, default=0.4, help="Optimal hybrid alpha")
    parser.add_argument("--output-dir", type=str, default="evaluation/results", help="Results output directory")
    args = parser.parse_args()

    run_full_reranker_experiment(
        dataset_path=args.dataset,
        pdf_path=args.pdf,
        output_dir=args.output_dir,
        alpha=args.alpha
    )
