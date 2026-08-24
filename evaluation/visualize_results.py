import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_all_visualizations(
    method_comparison_df: pd.DataFrame,
    alpha_experiment_df: pd.DataFrame,
    category_results_df: pd.DataFrame,
    output_dir: str = "evaluation/results"
) -> list[str]:
    """
    Generate publication-quality charts for IEEE paper evaluation.
    
    Charts:
        1. BM25 vs FAISS vs Hybrid Comparison (P@5, R@5, MRR)
        2. Alpha vs MRR Curve
        3. Alpha vs Precision@5 Curve
        4. Alpha vs Recall@5 Curve
        5. Category-wise MRR Comparison
    
    Returns:
        list[str]: List of generated chart filepaths
    """
    os.makedirs(output_dir, exist_ok=True)
    generated_files = []

    # Styling settings for academic publication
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

    # -------------------------------------------------------------
    # CHART 1: BM25 vs FAISS vs Hybrid Comparison
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = method_comparison_df["Method"].tolist()
    x = np.arange(len(methods))
    width = 0.25

    p5_col = "Precision@5" if "Precision@5" in method_comparison_df.columns else [c for c in method_comparison_df.columns if "Precision" in c][0]
    r5_col = "Recall@5" if "Recall@5" in method_comparison_df.columns else [c for c in method_comparison_df.columns if "Recall" in c][0]
    mrr_col = "MRR"

    p5_vals = method_comparison_df[p5_col].tolist()
    r5_vals = method_comparison_df[r5_col].tolist()
    mrr_vals = method_comparison_df[mrr_col].tolist()

    rects1 = ax.bar(x - width, p5_vals, width, label=p5_col, color="#2b5c8f")
    rects2 = ax.bar(x, r5_vals, width, label=r5_col, color="#3b9ab2")
    rects3 = ax.bar(x + width, mrr_vals, width, label="MRR", color="#e87a5d")

    ax.set_ylabel("Metric Score (0.0 - 1.0)")
    ax.set_title("Information Retrieval Performance: BM25 vs FAISS vs Hybrid Search", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontweight="bold")
    ax.legend(loc="upper left")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.6)

    # Attach score values on top of bars
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.3f}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    chart1_path = os.path.join(output_dir, "chart1_method_comparison.png")
    fig.savefig(chart1_path, dpi=300)
    plt.close(fig)
    generated_files.append(chart1_path)

    # -------------------------------------------------------------
    # CHART 2: Alpha vs MRR
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    alphas = alpha_experiment_df["Alpha"].tolist()
    mrrs = alpha_experiment_df["MRR"].tolist()

    ax.plot(alphas, mrrs, marker="o", color="#d95f02", linewidth=2.2, markersize=6, label="Hybrid MRR")
    best_idx = int(np.argmax(mrrs))
    ax.scatter([alphas[best_idx]], [mrrs[best_idx]], color="#7570b3", s=120, zorder=5,
               label=f"Optimal α = {alphas[best_idx]} (MRR: {mrrs[best_idx]:.3f})")

    ax.set_xlabel("Semantic Weight (α)")
    ax.set_ylabel("Mean Reciprocal Rank (MRR)")
    ax.set_title("Alpha Parameter Optimization: Semantic Weight vs MRR", fontweight="bold")
    ax.set_xticks(alphas)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    ax.set_ylim(min(0.0, min(mrrs) - 0.1), min(1.05, max(mrrs) + 0.15))

    plt.tight_layout()
    chart2_path = os.path.join(output_dir, "chart2_alpha_vs_mrr.png")
    fig.savefig(chart2_path, dpi=300)
    plt.close(fig)
    generated_files.append(chart2_path)

    # -------------------------------------------------------------
    # CHART 3: Alpha vs Precision@5
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    p5_alpha_col = "Precision@5" if "Precision@5" in alpha_experiment_df.columns else [c for c in alpha_experiment_df.columns if "Precision" in c][0]
    precisions = alpha_experiment_df[p5_alpha_col].tolist()

    ax.plot(alphas, precisions, marker="s", color="#1f78b4", linewidth=2.2, markersize=6, label=f"Hybrid {p5_alpha_col}")
    best_p_idx = int(np.argmax(precisions))
    ax.scatter([alphas[best_p_idx]], [precisions[best_p_idx]], color="#33a02c", s=120, zorder=5,
               label=f"Peak {p5_alpha_col} at α = {alphas[best_p_idx]} ({precisions[best_p_idx]:.3f})")

    ax.set_xlabel("Semantic Weight (α)")
    ax.set_ylabel(f"{p5_alpha_col} Score")
    ax.set_title(f"Alpha Parameter Optimization: Semantic Weight vs {p5_alpha_col}", fontweight="bold")
    ax.set_xticks(alphas)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    ax.set_ylim(min(0.0, min(precisions) - 0.1), min(1.05, max(precisions) + 0.15))

    plt.tight_layout()
    chart3_path = os.path.join(output_dir, "chart3_alpha_vs_precision.png")
    fig.savefig(chart3_path, dpi=300)
    plt.close(fig)
    generated_files.append(chart3_path)

    # -------------------------------------------------------------
    # CHART 4: Alpha vs Recall@5
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    r5_alpha_col = "Recall@5" if "Recall@5" in alpha_experiment_df.columns else [c for c in alpha_experiment_df.columns if "Recall" in c][0]
    recalls = alpha_experiment_df[r5_alpha_col].tolist()

    ax.plot(alphas, recalls, marker="^", color="#33a02c", linewidth=2.2, markersize=6, label=f"Hybrid {r5_alpha_col}")
    best_r_idx = int(np.argmax(recalls))
    ax.scatter([alphas[best_r_idx]], [recalls[best_r_idx]], color="#e31a1c", s=120, zorder=5,
               label=f"Peak {r5_alpha_col} at α = {alphas[best_r_idx]} ({recalls[best_r_idx]:.3f})")

    ax.set_xlabel("Semantic Weight (α)")
    ax.set_ylabel(f"{r5_alpha_col} Score")
    ax.set_title(f"Alpha Parameter Optimization: Semantic Weight vs {r5_alpha_col}", fontweight="bold")
    ax.set_xticks(alphas)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best")
    ax.set_ylim(min(0.0, min(recalls) - 0.1), min(1.05, max(recalls) + 0.15))

    plt.tight_layout()
    chart4_path = os.path.join(output_dir, "chart4_alpha_vs_recall.png")
    fig.savefig(chart4_path, dpi=300)
    plt.close(fig)
    generated_files.append(chart4_path)

    # -------------------------------------------------------------
    # CHART 5: Category-wise MRR Comparison
    # -------------------------------------------------------------
    if not category_results_df.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        cats = category_results_df["Category"].tolist()
        x_cat = np.arange(len(cats))
        w = 0.25

        bm25_mrr = category_results_df["BM25_MRR"].tolist()
        faiss_mrr = category_results_df["FAISS_MRR"].tolist()
        hybrid_mrr = category_results_df["Hybrid_MRR"].tolist()

        r1 = ax.bar(x_cat - w, bm25_mrr, w, label="BM25 MRR", color="#fdbf6f")
        r2 = ax.bar(x_cat, faiss_mrr, w, label="FAISS MRR", color="#a6cee3")
        r3 = ax.bar(x_cat + w, hybrid_mrr, w, label="Hybrid MRR", color="#b2df8a")

        ax.set_ylabel("Mean Reciprocal Rank (MRR)")
        ax.set_title("Category-Wise Retrieval Evaluation across Query Types", fontweight="bold")
        ax.set_xticks(x_cat)
        ax.set_xticklabels(cats, rotation=15, ha="right", fontweight="bold")
        ax.legend(loc="upper right")
        ax.set_ylim(0, 1.2)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

        for rects in [r1, r2, r3]:
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f"{height:.2f}",
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 2),
                            textcoords="offset points",
                            ha="center", va="bottom", fontsize=7.5)

        plt.tight_layout()
        chart5_path = os.path.join(output_dir, "chart5_category_mrr.png")
        fig.savefig(chart5_path, dpi=300)
        plt.close(fig)
        generated_files.append(chart5_path)

    return generated_files
