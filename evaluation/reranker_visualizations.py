import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import List


def generate_reranker_visualizations(
    reranker_comparison_df: pd.DataFrame,
    candidate_k_df: pd.DataFrame,
    reranker_category_df: pd.DataFrame,
    output_dir: str = "evaluation/results"
) -> List[str]:
    """
    Generate publication-quality charts (300 DPI) for the Cross-Encoder reranking evaluation.
    
    Charts:
        1. chart6_hybrid_vs_reranker.png — Hybrid vs Hybrid + Reranker (P@5, R@5, MRR)
        2. chart7_candidate_k_vs_mrr.png — Candidate Pool K vs MRR curve
        3. chart8_candidate_k_vs_recall.png — Candidate Pool K vs Recall@5 curve
        4. chart9_category_hybrid_vs_reranker.png — Category-wise MRR comparison
        5. chart10_four_way_comparison.png — BM25 vs FAISS vs Hybrid vs Hybrid+Reranker
    """
    os.makedirs(output_dir, exist_ok=True)
    generated_charts = []

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 13
    })

    # -----------------------------------------------------------------
    # CHART 1: Hybrid vs Hybrid + Reranker (P@5, R@5, MRR)
    # -----------------------------------------------------------------
    hyb_row = reranker_comparison_df[reranker_comparison_df["Method"].str.contains("Hybrid Search", case=False)]
    rer_row = reranker_comparison_df[reranker_comparison_df["Method"].str.contains("Reranker", case=False)]

    if not hyb_row.empty and not rer_row.empty:
        fig, ax = plt.subplots(figsize=(7, 4.8))
        metrics_names = ["Precision@5", "Recall@5", "MRR"]
        x = np.arange(len(metrics_names))
        width = 0.32

        hyb_vals = [
            float(hyb_row["Precision@5"].values[0]),
            float(hyb_row["Recall@5"].values[0]),
            float(hyb_row["MRR"].values[0])
        ]
        rer_vals = [
            float(rer_row["Precision@5"].values[0]),
            float(rer_row["Recall@5"].values[0]),
            float(rer_row["MRR"].values[0])
        ]

        b1 = ax.bar(x - width/2, hyb_vals, width, label="Hybrid Baseline (α=0.4)", color="#4575b4")
        b2 = ax.bar(x + width/2, rer_vals, width, label="Hybrid + Cross-Encoder Reranker", color="#d73027")

        ax.set_ylabel("Score (0.0 - 1.0)")
        ax.set_title("Hybrid Baseline vs Cross-Encoder Reranking Retrieval Performance", fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics_names, fontweight="bold")
        ax.legend(loc="upper left")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        for rects in [b1, b2]:
            for rect in rects:
                h = rect.get_height()
                ax.annotate(f"{h:.3f}",
                            xy=(rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=8.5, fontweight="bold")

        plt.tight_layout()
        c1_path = os.path.join(output_dir, "chart6_hybrid_vs_reranker.png")
        fig.savefig(c1_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c1_path)

    # -----------------------------------------------------------------
    # CHART 2: Candidate K vs MRR
    # -----------------------------------------------------------------
    if not candidate_k_df.empty:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        cand_k = candidate_k_df["Candidate_K"].tolist()
        mrrs = candidate_k_df["MRR"].tolist()

        ax.plot(cand_k, mrrs, marker="o", color="#7570b3", linewidth=2.3, markersize=7, label="Reranked MRR")
        best_k_idx = int(np.argmax(mrrs))
        ax.scatter([cand_k[best_k_idx]], [mrrs[best_k_idx]], color="#e7298a", s=140, zorder=5,
                   label=f"Optimal Candidate K = {cand_k[best_k_idx]} (MRR: {mrrs[best_k_idx]:.3f})")

        ax.set_xlabel("Candidate Pool Size (Candidate_K)")
        ax.set_ylabel("Mean Reciprocal Rank (MRR)")
        ax.set_title("Candidate Pool Size vs Cross-Encoder MRR", fontweight="bold")
        ax.set_xticks(cand_k)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="lower right")
        ax.set_ylim(min(0.0, min(mrrs) - 0.1), min(1.05, max(mrrs) + 0.15))

        plt.tight_layout()
        c2_path = os.path.join(output_dir, "chart7_candidate_k_vs_mrr.png")
        fig.savefig(c2_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c2_path)

    # -----------------------------------------------------------------
    # CHART 3: Candidate K vs Recall@5
    # -----------------------------------------------------------------
    if not candidate_k_df.empty and "Recall@5" in candidate_k_df.columns:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        recalls = candidate_k_df["Recall@5"].tolist()

        ax.plot(cand_k, recalls, marker="s", color="#1b9e77", linewidth=2.3, markersize=7, label="Reranked Recall@5")
        best_r_idx = int(np.argmax(recalls))
        ax.scatter([cand_k[best_r_idx]], [recalls[best_r_idx]], color="#d95f02", s=140, zorder=5,
                   label=f"Peak Recall@5 at K = {cand_k[best_r_idx]} ({recalls[best_r_idx]:.3f})")

        ax.set_xlabel("Candidate Pool Size (Candidate_K)")
        ax.set_ylabel("Recall@5 Score")
        ax.set_title("Candidate Pool Size vs Final Recall@5", fontweight="bold")
        ax.set_xticks(cand_k)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="lower right")
        ax.set_ylim(min(0.0, min(recalls) - 0.1), min(1.05, max(recalls) + 0.15))

        plt.tight_layout()
        c3_path = os.path.join(output_dir, "chart8_candidate_k_vs_recall.png")
        fig.savefig(c3_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c3_path)

    # -----------------------------------------------------------------
    # CHART 4: Category-Wise Hybrid vs Reranker MRR
    # -----------------------------------------------------------------
    if not reranker_category_df.empty:
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        cats = reranker_category_df["Category"].tolist()
        x_cat = np.arange(len(cats))
        w = 0.32

        hyb_cat_mrr = reranker_category_df["Hybrid_MRR"].tolist()
        rer_cat_mrr = reranker_category_df["Reranked_MRR"].tolist()

        r1 = ax.bar(x_cat - w/2, hyb_cat_mrr, w, label="Hybrid MRR", color="#4575b4")
        r2 = ax.bar(x_cat + w/2, rer_cat_mrr, w, label="Hybrid + Reranker MRR", color="#d73027")

        ax.set_ylabel("Mean Reciprocal Rank (MRR)")
        ax.set_title("Category-Wise Impact of Cross-Encoder Reranking", fontweight="bold")
        ax.set_xticks(x_cat)
        ax.set_xticklabels(cats, rotation=15, ha="right", fontweight="bold")
        ax.legend(loc="upper right")
        ax.set_ylim(0, 1.2)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        for rects in [r1, r2]:
            for rect in rects:
                h = rect.get_height()
                ax.annotate(f"{h:.2f}",
                            xy=(rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5)

        plt.tight_layout()
        c4_path = os.path.join(output_dir, "chart9_category_hybrid_vs_reranker.png")
        fig.savefig(c4_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c4_path)

    # -----------------------------------------------------------------
    # CHART 5: Four-Way Method Comparison (BM25 vs FAISS vs Hybrid vs Reranker)
    # -----------------------------------------------------------------
    if len(reranker_comparison_df) >= 4:
        fig, ax = plt.subplots(figsize=(9.5, 5))
        methods = ["BM25", "FAISS", "Hybrid (α=0.4)", "Hybrid + Reranker"]
        x_m = np.arange(len(methods))
        w = 0.25

        p5_vals = reranker_comparison_df["Precision@5"].tolist()
        r5_vals = reranker_comparison_df["Recall@5"].tolist()
        mrr_vals = reranker_comparison_df["MRR"].tolist()

        r_p5 = ax.bar(x_m - w, p5_vals, w, label="Precision@5", color="#2b5c8f")
        r_r5 = ax.bar(x_m, r5_vals, w, label="Recall@5", color="#3b9ab2")
        r_mrr = ax.bar(x_m + w, mrr_vals, w, label="MRR", color="#e87a5d")

        ax.set_ylabel("Score (0.0 - 1.0)")
        ax.set_title("Full Architecture Comparison: BM25 vs FAISS vs Hybrid vs Cross-Encoder", fontweight="bold")
        ax.set_xticks(x_m)
        ax.set_xticklabels(methods, fontweight="bold")
        ax.legend(loc="upper left")
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        for rects in [r_p5, r_r5, r_mrr]:
            for rect in rects:
                h = rect.get_height()
                ax.annotate(f"{h:.3f}",
                            xy=(rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        c5_path = os.path.join(output_dir, "chart10_four_way_comparison.png")
        fig.savefig(c5_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c5_path)

    return generated_charts
