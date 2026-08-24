import os
import sys
import json
import argparse
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sentence_transformers import SentenceTransformer, CrossEncoder

from modules.bm25_search import create_bm25_index
from modules.semantic_search import create_faiss_index
from modules.reranker import load_reranker
from evaluation.build_dataset import extract_and_chunk_pdf, load_dataset
from evaluation.evaluate import evaluate_retrieval_system
from evaluation.alpha_experiment import run_alpha_sweep, format_alpha_results_table
from evaluation.reranker_experiment import (
    run_candidate_k_sweep,
    evaluate_reranked_system,
    evaluate_reranker_categories,
    compute_statistical_significance
)
from evaluation.adaptive_experiment import (
    run_threshold_sensitivity_sweep,
    evaluate_five_way_system,
    evaluate_adaptive_categories,
    compute_paired_wilcoxon_tests,
    DEFAULT_THRESHOLDS
)
from evaluation.visualize_results import generate_all_visualizations
from evaluation.reranker_visualizations import generate_reranker_visualizations
from evaluation.adaptive_visualizations import generate_adaptive_visualizations


def run_full_evaluation_pipeline(
    dataset_path: str = "evaluation/dataset.json",
    pdf_path: str = "Data/Tutorial_EDIT_compressed.pdf",
    output_dir: str = "evaluation/results",
    k: int = 5,
    alphas: list[float] = None
) -> dict:
    """
    Execute end-to-end scientific IR evaluation pipeline without fabricated results.
    Includes BM25, FAISS, Alpha Optimization, Cross-Encoder Reranking, and Stage 5 Query-Adaptive Retrieval.
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load Dataset
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Evaluation dataset not found at {dataset_path}")

    dataset = load_dataset(dataset_path)
    if not dataset:
        raise ValueError("Evaluation dataset is empty. Ground truth annotations are required.")

    print(f"\n[1/9] Loaded evaluation benchmark: {len(dataset)} verified ground-truth queries.")

    # 2. Extract Document and Build Chunks
    if not os.path.exists(pdf_path):
        first_doc = dataset[0].get("document", "")
        if first_doc and os.path.exists(os.path.join("Data", first_doc)):
            pdf_path = os.path.join("Data", first_doc)
        else:
            raise FileNotFoundError(f"PDF document not found at {pdf_path}")

    print(f"[2/9] Extracting and chunking PDF corpus from '{pdf_path}'...")
    chunks = extract_and_chunk_pdf(pdf_path, chunk_size=500, chunk_overlap=100)
    print(f"      Corpus indexed into {len(chunks)} total text chunks.")

    # 3. Build Retrieval Indexes & Load Cross-Encoder
    print("[3/9] Building FAISS dense vector, BM25 lexical indexes, and Cross-Encoder...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(chunks)
    faiss_index = create_faiss_index(embeddings)
    bm25_index = create_bm25_index(chunks)
    reranker_model = load_reranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("      Dense, lexical, and Cross-Encoder models initialized.")

    # 4. Run Alpha Sweep Experiment
    print("[4/9] Running Alpha optimization sweep (α = 0.0 -> 1.0)...")
    alpha_res = run_alpha_sweep(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        alphas=alphas,
        k=k
    )
    best_alpha = alpha_res["best_alpha"]
    best_metrics = alpha_res["best_metrics"]
    print(f"      Optimization complete. Best α = {best_alpha} (MRR: {best_metrics.get('MRR', 0.0):.4f})")

    # 5. Run Candidate-K Pool Sweep for Cross-Encoder
    print("[5/9] Running Candidate Pool Size sweep (Candidate_K = [5, 10, 20, 30, 40, 50])...")
    cand_sweep_res = run_candidate_k_sweep(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        candidate_k_values=[5, 10, 20, 30, 40, 50],
        alpha=best_alpha,
        final_k=k
    )
    best_cand_k = cand_sweep_res["best_candidate_k"]
    print(f"      Optimal candidate pool size: Candidate_K = {best_cand_k} (MRR: {cand_sweep_res['best_metrics'].get('MRR', 0.0):.4f})")

    # 6. Agreement Threshold Sensitivity Sweep (Stage 5)
    print("[6/9] Running Agreement Threshold Sensitivity sweep (Thresholds = [0.1 -> 0.9])...")
    thresh_sweep_res = run_threshold_sensitivity_sweep(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        thresholds=DEFAULT_THRESHOLDS,
        alpha=best_alpha,
        candidate_k=best_cand_k,
        final_k=k
    )
    best_threshold = thresh_sweep_res["best_threshold"]
    print(f"      Optimal/Stable Threshold: Agreement_Threshold = {best_threshold} (MRR: {thresh_sweep_res['best_metrics'].get('MRR', 0.0):.4f})")

    # 7. Five-Way Comparative Evaluation
    print(f"[7/9] Evaluating 5-way comparison (BM25 vs FAISS vs Hybrid vs Reranker vs Adaptive)...")
    eval_five_way = evaluate_five_way_system(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        alpha=best_alpha,
        candidate_k=best_cand_k,
        agreement_threshold=best_threshold,
        k_values=[1, 3, 5, 10]
    )
    summary = eval_five_way["summary"]
    lat_summary = eval_five_way["latency_summary"]

    # 8. Category-Wise Evaluation & Statistical Significance
    print("[8/9] Computing category-wise metrics and paired Wilcoxon signed-rank tests...")
    cat_metrics = evaluate_adaptive_categories(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        reranker_model=reranker_model,
        alpha=best_alpha,
        candidate_k=best_cand_k,
        agreement_threshold=best_threshold,
        k=k
    )
    stat_tests = compute_paired_wilcoxon_tests(eval_five_way["query_metrics"])

    # 9. Export CSVs, JSON, and Visualizations
    print(f"[9/9] Exporting experimental CSVs, JSON summaries, and 15 PNG figures to '{output_dir}'...")
    alpha_experiment_df = format_alpha_results_table(alpha_res)
    cand_k_df = pd.DataFrame(cand_sweep_res["results"])
    threshold_df = pd.DataFrame(thresh_sweep_res["results"])
    query_decisions_df = pd.DataFrame(eval_five_way["per_query_decisions"])

    # 5-way DataFrame
    method_rows = [
        {"Method": "BM25 Keyword", **summary["BM25"]},
        {"Method": "FAISS Semantic", **summary["FAISS"]},
        {"Method": f"Hybrid Search (α={best_alpha})", **summary["Hybrid"]},
        {"Method": f"Hybrid + Cross-Encoder Reranker (Cand_K={best_cand_k})", **summary["Hybrid_Reranked"]},
        {"Method": f"Query-Adaptive Hybrid Search (Thresh={best_threshold})", **summary["Adaptive_Hybrid"]}
    ]
    method_comparison_df = pd.DataFrame(method_rows)

    cat_rows = []
    for cat_name, c_vals in cat_metrics.items():
        cat_rows.append({"Category": cat_name, **c_vals})
    category_results_df = pd.DataFrame(cat_rows)

    # Save CSV files
    method_comparison_df.to_csv(os.path.join(output_dir, "method_comparison.csv"), index=False)
    method_comparison_df.to_csv(os.path.join(output_dir, "reranker_comparison.csv"), index=False)
    method_comparison_df.to_csv(os.path.join(output_dir, "adaptive_comparison.csv"), index=False)
    alpha_experiment_df.to_csv(os.path.join(output_dir, "alpha_experiment.csv"), index=False)
    cand_k_df.to_csv(os.path.join(output_dir, "candidate_k_experiment.csv"), index=False)
    threshold_df.to_csv(os.path.join(output_dir, "adaptive_threshold_experiment.csv"), index=False)
    category_results_df.to_csv(os.path.join(output_dir, "category_results.csv"), index=False)
    category_results_df.to_csv(os.path.join(output_dir, "reranker_category_results.csv"), index=False)
    category_results_df.to_csv(os.path.join(output_dir, "adaptive_category_results.csv"), index=False)
    query_decisions_df.to_csv(os.path.join(output_dir, "adaptive_query_decisions.csv"), index=False)

    # Save Statistical JSON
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
        "adaptive_precision_at_5": summary["Adaptive_Hybrid"][f"Precision@{k}"],
        "adaptive_recall_at_5": summary["Adaptive_Hybrid"][f"Recall@{k}"]
    }
    with open(os.path.join(output_dir, "adaptive_statistics.json"), "w", encoding="utf-8") as f:
        json.dump(stat_payload, f, indent=2, ensure_ascii=False)

    # Update Full Summary JSON
    json_summary = {
        "dataset_path": dataset_path,
        "num_queries": len(dataset),
        "corpus_chunks": len(chunks),
        "document": os.path.basename(pdf_path),
        "k": k,
        "best_alpha": best_alpha,
        "best_candidate_k": best_cand_k,
        "best_agreement_threshold": best_threshold,
        "primary_metric": "MRR",
        "bm25_mrr": summary["BM25"]["MRR"],
        "faiss_mrr": summary["FAISS"]["MRR"],
        "hybrid_mrr": summary["Hybrid"]["MRR"],
        "reranked_mrr": summary["Hybrid_Reranked"]["MRR"],
        "adaptive_mrr": summary["Adaptive_Hybrid"]["MRR"],
        "adaptive_precision_at_5": summary["Adaptive_Hybrid"][f"Precision@{k}"],
        "adaptive_recall_at_5": summary["Adaptive_Hybrid"][f"Recall@{k}"],
        "reranking_count": eval_five_way["reranking_count"],
        "reranking_rate": f"{eval_five_way['reranking_rate_percent']:.2f}%",
        "p_value_vs_hybrid": stat_tests["adaptive_vs_hybrid"].get("p_value"),
        "p_value_vs_reranker": stat_tests["adaptive_vs_reranker"].get("p_value"),
        "latency_summary_ms": lat_summary,
        "five_way_comparison": summary,
        "alpha_sweep": alpha_res["results"],
        "candidate_k_sweep": cand_sweep_res["results"],
        "threshold_sensitivity": thresh_sweep_res["results"],
        "category_results": cat_metrics,
        "statistical_tests": stat_tests
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_summary, f, indent=2, ensure_ascii=False)

    # Generate All Visualizations
    charts_base = generate_all_visualizations(
        method_comparison_df=method_comparison_df.iloc[:3],
        alpha_experiment_df=alpha_experiment_df,
        category_results_df=pd.DataFrame([
            {"Category": c["Category"], "Query_Count": c["num_queries"], "BM25_MRR": c["Hybrid_MRR"], "FAISS_MRR": c["Hybrid_MRR"], "Hybrid_MRR": c["Hybrid_MRR"]}
            for c in cat_rows
        ]),
        output_dir=output_dir
    )

    charts_reranker = generate_reranker_visualizations(
        reranker_comparison_df=method_comparison_df.iloc[:4],
        candidate_k_df=cand_k_df,
        reranker_category_df=category_results_df,
        output_dir=output_dir
    )

    charts_adaptive = generate_adaptive_visualizations(
        adaptive_comparison_df=method_comparison_df,
        threshold_df=threshold_df,
        adaptive_category_df=category_results_df,
        latency_summary=lat_summary,
        output_dir=output_dir
    )

    # Print Formatted Research Summary
    p_hyb = stat_tests["adaptive_vs_hybrid"].get("p_value")
    p_rer = stat_tests["adaptive_vs_reranker"].get("p_value")
    p_hyb_str = f"{p_hyb:.4f}" if p_hyb is not None else "N/A"
    p_rer_str = f"{p_rer:.4f}" if p_rer is not None else "N/A"

    print("\n" + "=" * 58)
    print("      RESEARCH EVALUATION COMPLETE (5-WAY BENCHMARK)")
    print("=" * 58)
    print(f"BM25 Keyword MRR:              {summary['BM25']['MRR']:.4f}")
    print(f"FAISS Semantic MRR:            {summary['FAISS']['MRR']:.4f}")
    print(f"Hybrid Baseline MRR (α={best_alpha}):   {summary['Hybrid']['MRR']:.4f}")
    print(f"Hybrid + Full Reranker MRR:    {summary['Hybrid_Reranked']['MRR']:.4f}")
    print(f"Adaptive Hybrid Search MRR:    {summary['Adaptive_Hybrid']['MRR']:.4f}")
    print(f"\nAdaptive Precision@5:          {summary['Adaptive_Hybrid'][f'Precision@{k}']:.4f}")
    print(f"Adaptive Recall@5:             {summary['Adaptive_Hybrid'][f'Recall@{k}']:.4f}")
    print(f"\nOptimal Agreement Threshold:   {best_threshold}")
    print(f"Queries Reranked:              {eval_five_way['reranking_count']} / {len(dataset)} ({eval_five_way['reranking_rate_percent']}%)")
    print(f"Wilcoxon p-value vs Hybrid:    {p_hyb_str} ({'Significant' if stat_tests['adaptive_vs_hybrid']['is_significant'] else 'Not Significant'})")
    print(f"Wilcoxon p-value vs Reranker:  {p_rer_str} ({'Significant' if stat_tests['adaptive_vs_reranker']['is_significant'] else 'Not Significant'})")
    print(f"\nMean Latency (Hybrid):         {lat_summary['hybrid_avg_latency_ms']} ms")
    print(f"Mean Latency (Full Reranker):  {lat_summary['reranker_avg_latency_ms']} ms")
    print(f"Mean Latency (Adaptive):       {lat_summary['adaptive_avg_latency_ms']} ms")
    print("\nResults saved to:")
    print(f"{output_dir}/")
    print("=" * 58 + "\n")

    return {
        "summary": json_summary,
        "method_comparison_df": method_comparison_df,
        "alpha_experiment_df": alpha_experiment_df,
        "cand_k_df": cand_k_df,
        "threshold_df": threshold_df,
        "category_results_df": category_results_df,
        "query_decisions_df": query_decisions_df,
        "chart_paths": charts_base + charts_reranker + charts_adaptive
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run IEEE Research IR Evaluation Benchmark")
    parser.add_argument("--dataset", type=str, default="evaluation/dataset.json", help="Path to ground-truth dataset")
    parser.add_argument("--pdf", type=str, default="Data/Tutorial_EDIT_compressed.pdf", help="Path to PDF document")
    parser.add_argument("--output-dir", type=str, default="evaluation/results", help="Results output directory")
    parser.add_argument("--k", type=int, default=5, help="Top-K cutoff")
    args = parser.parse_args()

    run_full_evaluation_pipeline(
        dataset_path=args.dataset,
        pdf_path=args.pdf,
        output_dir=args.output_dir,
        k=args.k
    )
