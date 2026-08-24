import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import List


def generate_adaptive_visualizations(
    adaptive_comparison_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
    adaptive_category_df: pd.DataFrame,
    latency_summary: dict,
    output_dir: str = "evaluation/results"
) -> List[str]:
    """
    Generate publication-quality charts (300 DPI) for Stage 5 Query-Adaptive Retrieval.
    
    Charts:
        1. chart11_five_way_comparison.png — BM25 vs FAISS vs Hybrid vs Reranker vs Adaptive
        2. chart12_threshold_vs_mrr.png — Agreement Threshold vs MRR curve
        3. chart13_threshold_vs_recall.png — Agreement Threshold vs Recall@5 curve
        4. chart14_category_adaptive_comparison.png — Category-wise Adaptive vs Hybrid vs Reranker
        5. chart15_quality_vs_latency_tradeoff.png — MRR / Recall vs Reranking Rate & Latency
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
    # CHART 1: 5-Way Architecture Comparison
    # -----------------------------------------------------------------
    if len(adaptive_comparison_df) >= 5:
        fig, ax = plt.subplots(figsize=(10.5, 5.2))
        methods = ["BM25", "FAISS", "Hybrid (α=0.4)", "Full Reranker", "Adaptive Hybrid"]
        x_m = np.arange(len(methods))
        w = 0.25

        p5_vals = adaptive_comparison_df["Precision@5"].tolist()
        r5_vals = adaptive_comparison_df["Recall@5"].tolist()
        mrr_vals = adaptive_comparison_df["MRR"].tolist()

        r_p5 = ax.bar(x_m - w, p5_vals, w, label="Precision@5", color="#2b5c8f")
        r_r5 = ax.bar(x_m, r5_vals, w, label="Recall@5", color="#3b9ab2")
        r_mrr = ax.bar(x_m + w, mrr_vals, w, label="MRR", color="#e87a5d")

        ax.set_ylabel("Metric Score (0.0 - 1.0)")
        ax.set_title("5-Way Architecture Comparison: From Lexical to Query-Adaptive Search", fontweight="bold")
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
                            ha="center", va="bottom", fontsize=8, fontweight="bold")

        plt.tight_layout()
        c1_path = os.path.join(output_dir, "chart11_five_way_comparison.png")
        fig.savefig(c1_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c1_path)

    # -----------------------------------------------------------------
    # CHART 2: Agreement Threshold vs MRR
    # -----------------------------------------------------------------
    if not threshold_df.empty:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        threshs = threshold_df["Agreement_Threshold"].tolist()
        mrrs = threshold_df["MRR"].tolist()

        ax.plot(threshs, mrrs, marker="o", color="#2c7bb6", linewidth=2.3, markersize=7, label="Adaptive MRR")
        best_t_idx = int(np.argmax(mrrs))
        ax.scatter([threshs[best_t_idx]], [mrrs[best_t_idx]], color="#d7191c", s=140, zorder=5,
                   label=f"Optimal Threshold = {threshs[best_t_idx]} (MRR: {mrrs[best_t_idx]:.3f})")

        ax.set_xlabel("Agreement Decision Threshold")
        ax.set_ylabel("Mean Reciprocal Rank (MRR)")
        ax.set_title("Agreement Threshold Sensitivity vs Mean Reciprocal Rank", fontweight="bold")
        ax.set_xticks(threshs)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="best")
        ax.set_ylim(min(0.0, min(mrrs) - 0.1), min(1.05, max(mrrs) + 0.15))

        plt.tight_layout()
        c2_path = os.path.join(output_dir, "chart12_threshold_vs_mrr.png")
        fig.savefig(c2_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c2_path)

    # -----------------------------------------------------------------
    # CHART 3: Agreement Threshold vs Recall@5
    # -----------------------------------------------------------------
    if not threshold_df.empty and "Recall@5" in threshold_df.columns:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        recalls = threshold_df["Recall@5"].tolist()

        ax.plot(threshs, recalls, marker="s", color="#31a354", linewidth=2.3, markersize=7, label="Adaptive Recall@5")
        best_r_idx = int(np.argmax(recalls))
        ax.scatter([threshs[best_r_idx]], [recalls[best_r_idx]], color="#756bb1", s=140, zorder=5,
                   label=f"Peak Recall@5 at Threshold = {threshs[best_r_idx]} ({recalls[best_r_idx]:.3f})")

        ax.set_xlabel("Agreement Decision Threshold")
        ax.set_ylabel("Recall@5 Score")
        ax.set_title("Agreement Threshold vs Retrieval Recall@5", fontweight="bold")
        ax.set_xticks(threshs)
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend(loc="best")
        ax.set_ylim(min(0.0, min(recalls) - 0.1), min(1.05, max(recalls) + 0.15))

        plt.tight_layout()
        c3_path = os.path.join(output_dir, "chart13_threshold_vs_recall.png")
        fig.savefig(c3_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c3_path)

    # -----------------------------------------------------------------
    # CHART 4: Category-Wise Adaptive vs Hybrid vs Reranker MRR
    # -----------------------------------------------------------------
    if not adaptive_category_df.empty:
        fig, ax = plt.subplots(figsize=(9.5, 5))
        cats = adaptive_category_df["Category"].tolist()
        x_cat = np.arange(len(cats))
        w = 0.25

        hyb_cat_mrr = adaptive_category_df["Hybrid_MRR"].tolist()
        rer_cat_mrr = adaptive_category_df["Reranked_MRR"].tolist()
        adt_cat_mrr = adaptive_category_df["Adaptive_MRR"].tolist()

        r1 = ax.bar(x_cat - w, hyb_cat_mrr, w, label="Hybrid MRR", color="#74add1")
        r2 = ax.bar(x_cat, rer_cat_mrr, w, label="Full Reranker MRR", color="#f46d43")
        r3 = ax.bar(x_cat + w, adt_cat_mrr, w, label="Adaptive Hybrid MRR", color="#313695")

        ax.set_ylabel("Mean Reciprocal Rank (MRR)")
        ax.set_title("Category-Wise Performance: Hybrid vs Reranker vs Query-Adaptive", fontweight="bold")
        ax.set_xticks(x_cat)
        ax.set_xticklabels(cats, rotation=15, ha="right", fontweight="bold")
        ax.legend(loc="upper right")
        ax.set_ylim(0, 1.25)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        for rects in [r1, r2, r3]:
            for rect in rects:
                h = rect.get_height()
                ax.annotate(f"{h:.2f}",
                            xy=(rect.get_x() + rect.get_width() / 2, h),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5)

        plt.tight_layout()
        c4_path = os.path.join(output_dir, "chart14_category_adaptive_comparison.png")
        fig.savefig(c4_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c4_path)

    # -----------------------------------------------------------------
    # CHART 5: Retrieval Quality vs Reranking Rate & Latency Tradeoff
    # -----------------------------------------------------------------
    if not threshold_df.empty:
        fig, ax1 = plt.subplots(figsize=(8.5, 5))

        rates = threshold_df["Reranking_Rate_Percent"].tolist()
        mrrs = threshold_df["MRR"].tolist()
        threshs = threshold_df["Agreement_Threshold"].tolist()

        color = "#1f77b4"
        ax1.set_xlabel("Agreement Threshold (Increasing Reranker Invocation)")
        ax1.set_ylabel("Mean Reciprocal Rank (MRR)", color=color)
        p1 = ax1.plot(threshs, mrrs, color=color, marker="o", linewidth=2.2, label="MRR")
        ax1.tick_params(axis="y", labelcolor=color)
        ax1.set_ylim(0.4, 0.8)

        ax2 = ax1.twinx()
        color2 = "#d62728"
        ax2.set_ylabel("Reranking Rate (%)", color=color2)
        p2 = ax2.plot(threshs, rates, color=color2, marker="^", linestyle="--", linewidth=2.2, label="Reranking Rate (%)")
        ax2.tick_params(axis="y", labelcolor=color2)
        ax2.set_ylim(0, 110)

        lines = p1 + p2
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="lower left")

        plt.title("Retrieval Accuracy vs Computational Overhead (Reranking Rate)", fontweight="bold")
        plt.tight_layout()
        c5_path = os.path.join(output_dir, "chart15_quality_vs_latency_tradeoff.png")
        fig.savefig(c5_path, dpi=300)
        plt.close(fig)
        generated_charts.append(c5_path)

    return generated_charts
