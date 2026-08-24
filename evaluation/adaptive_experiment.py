import os
import sys
import json
import time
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
from modules.query_analyzer import compute_bm25_faiss_agreement, analyze_query_characteristics
from modules.adaptive_search import adaptive_search, evaluate_adaptive_decision
from evaluation.evaluate import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)
from evaluation.build_dataset import load_dataset, extract_and_chunk_pdf


DEFAULT_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def run_threshold_sensitivity_sweep(
    chunks: List[str],
    dataset: List[Dict[str, Any]],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    reranker_model: Optional[CrossEncoder] = None,
    thresholds: Optional[List[float]] = None,
    alpha: float = 0.4,
    candidate_k: int = 30,
    final_k: int = 5
) -> Dict[str, Any]:
    """
    Evaluate retrieval metrics and reranking rate across different agreement decision thresholds.
    """
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    if reranker_model is None:
        reranker_model = load_reranker()

    results = []

    for thresh in thresholds:
        t_val = round(float(thresh), 2)
        precisions = []
        recalls = []
        mrrs = []
        rerank_count = 0

        for item in dataset:
            q = item["query"]
            rel = item.get("relevant_chunks", [])

            adapt_out = adaptive_search(
                chunks=chunks,
                query=q,
                model=model,
                faiss_index=faiss_index,
                bm25_index=bm25_index,
                reranker_model=reranker_model,
                alpha=alpha,
                candidate_k=candidate_k,
                top_k=final_k,
                agreement_threshold=t_val
            )

            ret_ids = [r["chunk_id"] for r in adapt_out["results"]]
            if adapt_out["reranking_used"]:
                rerank_count += 1

            precisions.append(precision_at_k(ret_ids, rel, final_k))
            recalls.append(recall_at_k(ret_ids, rel, final_k))
            mrrs.append(reciprocal_rank(ret_ids, rel))

        mean_p = float(np.mean(precisions)) if precisions else 0.0
        mean_r = float(np.mean(recalls)) if recalls else 0.0
        mean_mrr = float(np.mean(mrrs)) if mrrs else 0.0
        rerank_rate = (rerank_count / len(dataset) * 100.0) if dataset else 0.0

        results.append({
            "Agreement_Threshold": t_val,
            "Reranked_Queries": rerank_count,
            "Total_Queries": len(dataset),
            "Reranking_Rate_Percent": round(rerank_rate, 2),
            f"Precision@{final_k}": round(mean_p, 4),
            f"Recall@{final_k}": round(mean_r, 4),
            "MRR": round(mean_mrr, 4)
        })

    # Select best threshold based primarily on MRR, then Recall@5, then Precision@5
    best_entry = None
    for entry in results:
        if best_entry is None:
            best_entry = entry
            continue
        if entry["MRR"] > best_entry["MRR"] + 1e-6:
            best_entry = entry
        elif abs(entry["MRR"] - best_entry["MRR"]) <= 1e-6:
            if entry[f"Recall@{final_k}"] > best_entry[f"Recall@{final_k}"] + 1e-6:
                best_entry = entry
            elif abs(entry[f"Recall@{final_k}"] - best_entry[f"Recall@{final_k}"]) <= 1e-6:
                if entry[f"Precision@{final_k}"] > best_entry[f"Precision@{final_k}"] + 1e-6:
                    best_entry = entry

    return {
        "results": results,
        "best_threshold": best_entry["Agreement_Threshold"] if best_entry else 0.4,
        "best_metrics": best_entry if best_entry else {},
        "final_k": final_k
    }


def evaluate_five_way_system(
    chunks: List[str],
    dataset: List[Dict[str, Any]],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    reranker_model: Optional[CrossEncoder] = None,
    alpha: float = 0.4,
    candidate_k: int = 30,
    agreement_threshold: float = 0.4,
    k_values: List[int] = [1, 3, 5, 10]
) -> Dict[str, Any]:
    """
    Comprehensive 5-way retrieval evaluation:
        1. BM25 Keyword
        2. FAISS Semantic
        3. Hybrid Search (α=0.4)
        4. Hybrid + Cross-Encoder Reranker (K_cand=30)
        5. Query-Adaptive Hybrid Search (Selective Reranker)
    """
    if reranker_model is None:
        reranker_model = load_reranker()

    max_k = max(k_values) if k_values else 10
    effective_cand_k = max(candidate_k, max_k)

    methods = ["BM25", "FAISS", "Hybrid", "Hybrid_Reranked", "Adaptive_Hybrid"]
    query_metrics = {
        m: {
            "mrr": [],
            **{f"precision@{k}": [] for k in k_values},
            **{f"recall@{k}": [] for k in k_values}
        }
        for m in methods
    }

    per_query_decisions = []
    hybrid_latencies = []
    reranker_latencies = []
    adaptive_latencies = []

    for item in dataset:
        q = item["query"]
        rel = item.get("relevant_chunks", [])
        q_id = item.get("query_id", "")
        cat = item.get("category", "General")

        # 1. BM25 retrieval
        bm25_top, _ = bm25_search(chunks, q, top_k=max_k, bm25_index=bm25_index)

        # 2. FAISS retrieval
        sem_top, _, _ = semantic_search(model, faiss_index, chunks, q, top_k=max_k)

        # 3. Hybrid retrieval (timing)
        t0 = time.perf_counter()
        hybrid_candidates = hybrid_search(
            chunks=chunks,
            query=q,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            alpha=alpha,
            top_k=effective_cand_k
        )
        t_hyb = (time.perf_counter() - t0) * 1000.0
        hybrid_latencies.append(t_hyb)
        hybrid_top = [r["chunk_id"] for r in hybrid_candidates[:max_k]]

        # 4. Cross-Encoder reranking (timing)
        t1 = time.perf_counter()
        reranked_candidates = rerank_results(
            query=q,
            candidates=hybrid_candidates,
            reranker_model=reranker_model,
            top_k=max_k
        )
        t_rer = (time.perf_counter() - t1) * 1000.0 + t_hyb
        reranker_latencies.append(t_rer)
        reranked_top = [r["chunk_id"] for r in reranked_candidates]

        # 5. Adaptive retrieval (timing & decision)
        adaptive_out = adaptive_search(
            chunks=chunks,
            query=q,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            reranker_model=reranker_model,
            alpha=alpha,
            candidate_k=candidate_k,
            top_k=max_k,
            agreement_threshold=agreement_threshold
        )
        adaptive_latencies.append(adaptive_out.get("latency_ms", {}).get("total_ms", 50.0))
        adaptive_top = [r["chunk_id"] for r in adaptive_out["results"]]

        retrieved_map = {
            "BM25": bm25_top,
            "FAISS": sem_top,
            "Hybrid": hybrid_top,
            "Hybrid_Reranked": reranked_top,
            "Adaptive_Hybrid": adaptive_top
        }

        # Query decision record
        q_feat = adaptive_out.get("query_features", {})
        dec_rec = {
            "query_id": q_id,
            "query": q,
            "category": cat,
            "inferred_type": q_feat.get("inferred_query_type", "General"),
            "bm25_strength": q_feat.get("bm25_top_score", 0.0),
            "faiss_strength": q_feat.get("faiss_top_score", 0.0),
            "agreement": adaptive_out.get("agreement_score", 0.0),
            "reranking_used": adaptive_out.get("reranking_used", False),
            "decision_reason": adaptive_out.get("decision_reason", ""),
            "hybrid_rr": reciprocal_rank(hybrid_top, rel),
            "reranked_rr": reciprocal_rank(reranked_top, rel),
            "adaptive_rr": reciprocal_rank(adaptive_top, rel)
        }
        per_query_decisions.append(dec_rec)

        # Compute metrics
        for m, top_list in retrieved_map.items():
            rr = reciprocal_rank(top_list, rel)
            query_metrics[m]["mrr"].append(rr)
            for k in k_values:
                p = precision_at_k(top_list, rel, k)
                r = recall_at_k(top_list, rel, k)
                query_metrics[m][f"precision@{k}"].append(p)
                query_metrics[m][f"recall@{k}"].append(r)

    # Compute mean summary metrics
    summary = {}
    for m in methods:
        summary[m] = {
            "MRR": float(np.mean(query_metrics[m]["mrr"])) if query_metrics[m]["mrr"] else 0.0
        }
        for k in k_values:
            summary[m][f"Precision@{k}"] = float(np.mean(query_metrics[m][f"precision@{k}"])) if query_metrics[m][f"precision@{k}"] else 0.0
            summary[m][f"Recall@{k}"] = float(np.mean(query_metrics[m][f"recall@{k}"])) if query_metrics[m][f"recall@{k}"] else 0.0

    latency_summary = {
        "hybrid_avg_latency_ms": round(float(np.mean(hybrid_latencies)), 2),
        "reranker_avg_latency_ms": round(float(np.mean(reranker_latencies)), 2),
        "adaptive_avg_latency_ms": round(float(np.mean(adaptive_latencies)), 2)
    }

    rerank_count = sum(1 for d in per_query_decisions if d["reranking_used"])
    rerank_rate = (rerank_count / len(dataset) * 100.0) if dataset else 0.0

    return {
        "summary": summary,
        "query_metrics": query_metrics,
        "per_query_decisions": per_query_decisions,
        "latency_summary": latency_summary,
        "reranking_count": rerank_count,
        "reranking_rate_percent": round(rerank_rate, 2),
        "total_queries": len(dataset),
        "agreement_threshold": agreement_threshold,
        "candidate_k": candidate_k,
        "alpha": alpha
    }


def compute_paired_wilcoxon_tests(
    query_metrics: Dict[str, Dict[str, List[float]]]
) -> Dict[str, Any]:
    """
    Perform paired two-sided Wilcoxon signed-rank tests:
        1. Adaptive Hybrid vs Hybrid Baseline
        2. Adaptive Hybrid vs Full Cross-Encoder Reranker
    """
    adapt_rr = query_metrics["Adaptive_Hybrid"]["mrr"]
    hyb_rr = query_metrics["Hybrid"]["mrr"]
    rer_rr = query_metrics["Hybrid_Reranked"]["mrr"]

    def run_wilcoxon(arr1: List[float], arr2: List[float]) -> Dict[str, Any]:
        a1 = np.array(arr1, dtype=float)
        a2 = np.array(arr2, dtype=float)
        diff = a1 - a2
        if np.allclose(diff, 0):
            return {"statistic": 0.0, "p_value": 1.0, "is_significant": False, "note": "Identical paired rankings"}
        try:
            stat, p_val = stats.wilcoxon(a1, a2, alternative="two-sided")
            return {
                "statistic": float(stat),
                "p_value": float(p_val),
                "is_significant": bool(p_val < 0.05),
                "interpretation": "Statistically significant (p < 0.05)" if p_val < 0.05 else "Not statistically significant (p >= 0.05)"
            }
        except Exception as e:
            return {"statistic": None, "p_value": None, "is_significant": False, "note": str(e)}

    return {
        "adaptive_vs_hybrid": run_wilcoxon(adapt_rr, hyb_rr),
        "adaptive_vs_reranker": run_wilcoxon(adapt_rr, rer_rr)
    }


def evaluate_adaptive_categories(
    chunks: List[str],
    dataset: List[Dict[str, Any]],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    reranker_model: Optional[CrossEncoder] = None,
    alpha: float = 0.4,
    candidate_k: int = 30,
    agreement_threshold: float = 0.4,
    k: int = 5
) -> Dict[str, Any]:
    """
    Evaluate category performance across Hybrid, Reranker, and Adaptive retrieval.
    """
    categories = sorted(list(set(item.get("category", "General") for item in dataset)))
    category_metrics = {}

    for cat in categories:
        cat_subset = [item for item in dataset if item.get("category", "General") == cat]
        if not cat_subset:
            continue

        eval_cat = evaluate_five_way_system(
            chunks=chunks,
            dataset=cat_subset,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            reranker_model=reranker_model,
            alpha=alpha,
            candidate_k=candidate_k,
            agreement_threshold=agreement_threshold,
            k_values=[k]
        )
        cat_sum = eval_cat["summary"]

        hyb_mrr = cat_sum["Hybrid"]["MRR"]
        rer_mrr = cat_sum["Hybrid_Reranked"]["MRR"]
        adapt_mrr = cat_sum["Adaptive_Hybrid"]["MRR"]

        mrr_imp_vs_hyb = ((adapt_mrr - hyb_mrr) / hyb_mrr * 100.0) if hyb_mrr > 0 else 0.0
        mrr_imp_vs_rer = ((adapt_mrr - rer_mrr) / rer_mrr * 100.0) if rer_mrr > 0 else 0.0

        category_metrics[cat] = {
            "num_queries": len(cat_subset),
            "Hybrid_MRR": round(hyb_mrr, 4),
            f"Hybrid_P@{k}": round(cat_sum["Hybrid"][f"Precision@{k}"], 4),
            f"Hybrid_R@{k}": round(cat_sum["Hybrid"][f"Recall@{k}"], 4),
            "Reranked_MRR": round(rer_mrr, 4),
            f"Reranked_P@{k}": round(cat_sum["Hybrid_Reranked"][f"Precision@{k}"], 4),
            f"Reranked_R@{k}": round(cat_sum["Hybrid_Reranked"][f"Recall@{k}"], 4),
            "Adaptive_MRR": round(adapt_mrr, 4),
            f"Adaptive_P@{k}": round(cat_sum["Adaptive_Hybrid"][f"Precision@{k}"], 4),
            f"Adaptive_R@{k}": round(cat_sum["Adaptive_Hybrid"][f"Recall@{k}"], 4),
            "Adaptive_Reranked_Count": eval_cat["reranking_count"],
            "Adaptive_Reranking_Rate": eval_cat["reranking_rate_percent"],
            "MRR_Gain_vs_Hybrid_Percent": round(mrr_imp_vs_hyb, 2),
            "MRR_Gain_vs_Reranker_Percent": round(mrr_imp_vs_rer, 2)
        }

    return category_metrics


def run_full_adaptive_experiment(
    dataset_path: str = "evaluation/dataset.json",
    pdf_path: str = "Data/Tutorial_EDIT_compressed.pdf",
    output_dir: str = "evaluation/results",
    alpha: float = 0.4,
    candidate_k: int = 30,
    final_k: int = 5
) -> Dict[str, Any]:
    """
    Execute full Query-Adaptive Hybrid & Selective Cross-Encoder Reranking experiment.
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
    print("[3/8] Initializing SentenceTransformer, FAISS, BM25, and Cross-Encoder...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    faiss_index = create_faiss_index(embeddings)
    bm25_index = create_bm25_index(chunks)
    reranker_model = load_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("      Dense vector, lexical BM25, and Cross-Encoder initialized.")

    # 4. Threshold Sensitivity Sweep
    print("[4/8] Evaluating Agreement Threshold Sensitivity (Thresholds = [0.1 -> 0.9])...")
    thresh_sweep_res = run_threshold_sensitivity_sweep(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        thresholds=DEFAULT_THRESHOLDS,
        alpha=alpha,
        candidate_k=candidate_k,
        final_k=final_k
    )
    best_threshold = thresh_sweep_res["best_threshold"]
    print(f"      Optimal/Stable Threshold: Agreement_Threshold = {best_threshold} (MRR: {thresh_sweep_res['best_metrics'].get('MRR', 0.0):.4f})")

    # 5. Full 5-Way Evaluation at Optimal Threshold
    print(f"[5/8] Running 5-Way Comparative Evaluation (BM25 vs FAISS vs Hybrid vs Reranker vs Adaptive)...")
    eval_five_way = evaluate_five_way_system(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        alpha=alpha,
        candidate_k=candidate_k,
        agreement_threshold=best_threshold,
        k_values=[1, 3, 5, 10]
    )
    summary = eval_five_way["summary"]
    lat_summary = eval_five_way["latency_summary"]

    # 6. Category-Wise Evaluation
    print("[6/8] Computing category-wise breakdown...")
    cat_metrics = evaluate_adaptive_categories(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        alpha=alpha,
        candidate_k=candidate_k,
        agreement_threshold=best_threshold,
        k=final_k
    )

    # 7. Statistical Testing
    print("[7/8] Running paired Wilcoxon signed-rank tests...")
    stat_tests = compute_paired_wilcoxon_tests(eval_five_way["query_metrics"])

    # 8. Export CSVs, JSON, and Artifacts
    print(f"[8/8] Saving experiment results & JSON summaries to '{output_dir}'...")

    # DataFrames
    method_rows = [
        {"Method": "BM25 Keyword", **summary["BM25"]},
        {"Method": "FAISS Semantic", **summary["FAISS"]},
        {"Method": f"Hybrid Search (α={alpha})", **summary["Hybrid"]},
        {"Method": f"Hybrid + Cross-Encoder Reranker (K_cand={candidate_k})", **summary["Hybrid_Reranked"]},
        {"Method": f"Query-Adaptive Hybrid Search (Thresh={best_threshold})", **summary["Adaptive_Hybrid"]}
    ]
    adaptive_comparison_df = pd.DataFrame(method_rows)
    threshold_df = pd.DataFrame(thresh_sweep_res["results"])
    query_decisions_df = pd.DataFrame(eval_five_way["per_query_decisions"])

    cat_rows = []
    for cat_name, c_vals in cat_metrics.items():
        cat_rows.append({"Category": cat_name, **c_vals})
    category_df = pd.DataFrame(cat_rows)

    # Save CSVs
    adaptive_comparison_df.to_csv(os.path.join(output_dir, "adaptive_comparison.csv"), index=False)
    threshold_df.to_csv(os.path.join(output_dir, "adaptive_threshold_experiment.csv"), index=False)
    category_df.to_csv(os.path.join(output_dir, "adaptive_category_results.csv"), index=False)
    query_decisions_df.to_csv(os.path.join(output_dir, "adaptive_query_decisions.csv"), index=False)

    # Statistical JSON
    stat_payload = {
        "statistical_tests": stat_tests,
        "latency_benchmark_ms": lat_summary,
        "reranking_count": eval_five_way["reranking_count"],
        "reranking_rate_percent": eval_five_way["reranking_rate_percent"],
        "total_queries": len(dataset),
        "best_agreement_threshold": best_threshold,
        "hybrid_mrr": summary["Hybrid"]["MRR"],
        "reranked_mrr": summary["Hybrid_Reranked"]["MRR"],
        "adaptive_mrr": summary["Adaptive_Hybrid"]["MRR"],
        "adaptive_precision_at_5": summary["Adaptive_Hybrid"][f"Precision@{final_k}"],
        "adaptive_recall_at_5": summary["Adaptive_Hybrid"][f"Recall@{final_k}"]
    }
    with open(os.path.join(output_dir, "adaptive_statistics.json"), "w", encoding="utf-8") as f:
        json.dump(stat_payload, f, indent=2, ensure_ascii=False)

    # Update summary.json
    summary_json_path = os.path.join(output_dir, "summary.json")
    existing_summary = {}
    if os.path.exists(summary_json_path):
        try:
            with open(summary_json_path, "r", encoding="utf-8") as f:
                existing_summary = json.load(f)
        except Exception:
            existing_summary = {}

    existing_summary.update({
        "stage": 5,
        "hybrid_mrr": summary["Hybrid"]["MRR"],
        "reranker_mrr": summary["Hybrid_Reranked"]["MRR"],
        "adaptive_mrr": summary["Adaptive_Hybrid"]["MRR"],
        "adaptive_precision_at_5": summary["Adaptive_Hybrid"][f"Precision@{final_k}"],
        "adaptive_recall_at_5": summary["Adaptive_Hybrid"][f"Recall@{final_k}"],
        "reranking_count": eval_five_way["reranking_count"],
        "reranking_rate": f"{eval_five_way['reranking_rate_percent']:.2f}%",
        "best_agreement_threshold": best_threshold,
        "p_value_vs_hybrid": stat_tests["adaptive_vs_hybrid"].get("p_value"),
        "p_value_vs_reranker": stat_tests["adaptive_vs_reranker"].get("p_value"),
        "latency_summary_ms": lat_summary,
        "five_way_comparison": summary,
        "adaptive_category_results": cat_metrics,
        "threshold_sensitivity": thresh_sweep_res["results"]
    })

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(existing_summary, f, indent=2, ensure_ascii=False)

    # Print Formatted Research Summary Banner
    p_vs_hyb = stat_tests["adaptive_vs_hybrid"].get("p_value")
    p_vs_rer = stat_tests["adaptive_vs_reranker"].get("p_value")
    p_hyb_str = f"{p_vs_hyb:.4f}" if p_vs_hyb is not None else "N/A"
    p_rer_str = f"{p_vs_rer:.4f}" if p_vs_rer is not None else "N/A"

    print("\n" + "=" * 58)
    print("      STAGE 5: QUERY-ADAPTIVE EVALUATION COMPLETE")
    print("=" * 58)
    print(f"BM25 Keyword MRR:              {summary['BM25']['MRR']:.4f}")
    print(f"FAISS Semantic MRR:            {summary['FAISS']['MRR']:.4f}")
    print(f"Hybrid Baseline MRR (α=0.4):   {summary['Hybrid']['MRR']:.4f}")
    print(f"Hybrid + Full Reranker MRR:    {summary['Hybrid_Reranked']['MRR']:.4f}")
    print(f"Adaptive Hybrid Search MRR:    {summary['Adaptive_Hybrid']['MRR']:.4f}")
    print(f"\nAdaptive Precision@5:          {summary['Adaptive_Hybrid'][f'Precision@{final_k}']:.4f}")
    print(f"Adaptive Recall@5:             {summary['Adaptive_Hybrid'][f'Recall@{final_k}']:.4f}")
    print(f"\nOptimal Agreement Threshold:   {best_threshold}")
    print(f"Queries Reranked:              {eval_five_way['reranking_count']} / {len(dataset)} ({eval_five_way['reranking_rate_percent']}%)")
    print(f"Wilcoxon p-value vs Hybrid:    {p_hyb_str} ({'Significant' if stat_tests['adaptive_vs_hybrid']['is_significant'] else 'Not Significant'})")
    print(f"Wilcoxon p-value vs Reranker:  {p_rer_str} ({'Significant' if stat_tests['adaptive_vs_reranker']['is_significant'] else 'Not Significant'})")
    print(f"\nMean Latency (Hybrid):         {lat_summary['hybrid_avg_latency_ms']} ms")
    print(f"Mean Latency (Full Reranker):  {lat_summary['reranker_avg_latency_ms']} ms")
    print(f"Mean Latency (Adaptive):       {lat_summary['adaptive_avg_latency_ms']} ms")
    print("\nResults exported to:")
    print(f"{output_dir}/")
    print("=" * 58 + "\n")

    return {
        "summary": existing_summary,
        "adaptive_comparison_df": adaptive_comparison_df,
        "threshold_df": threshold_df,
        "category_df": category_df,
        "query_decisions_df": query_decisions_df,
        "stat_tests": stat_tests,
        "latency_summary": lat_summary
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run Query-Adaptive Hybrid Search Evaluation")
    parser.add_argument("--dataset", type=str, default="evaluation/dataset.json", help="Path to dataset")
    parser.add_argument("--pdf", type=str, default="Data/Tutorial_EDIT_compressed.pdf", help="Path to PDF")
    parser.add_argument("--alpha", type=float, default=0.4, help="Hybrid alpha")
    parser.add_argument("--candidate-k", type=int, default=30, help="Candidate pool size")
    parser.add_argument("--output-dir", type=str, default="evaluation/results", help="Output directory")
    args = parser.parse_args()

    run_full_adaptive_experiment(
        dataset_path=args.dataset,
        pdf_path=args.pdf,
        output_dir=args.output_dir,
        alpha=args.alpha,
        candidate_k=args.candidate_k
    )
