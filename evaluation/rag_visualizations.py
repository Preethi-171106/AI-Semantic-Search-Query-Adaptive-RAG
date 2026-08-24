"""
Publication-Quality (300 DPI) Visualizations for RAG Evaluation Layer.
Generates 10 academic figures saved to evaluation/results/rag_figures/
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Any


def setup_matplotlib_style():
    """Configure academic IEEE publication style for plots."""
    plt.rcParams.update({
        "font.sans-serif": "DejaVu Sans",
        "font.family": "sans-serif",
        "figure.titlesize": 13,
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "figure.autolayout": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--"
    })


def generate_all_rag_visualizations(
    summary_df: pd.DataFrame,
    per_query_df: pd.DataFrame,
    output_dir: str = "evaluation/results/rag_figures"
) -> List[str]:
    """
    Generate 10 publication-quality 300 DPI charts for RAG evaluation.
    """
    os.makedirs(output_dir, exist_ok=True)
    setup_matplotlib_style()
    generated_files = []

    palette = {
        "BM25 + RAG": "#e65100",
        "FAISS + RAG": "#1b5e20",
        "Hybrid + RAG": "#0d47a1",
        "Full Cross-Encoder + RAG": "#880e4f",
        "Query-Adaptive Hybrid + RAG": "#4a148c"
    }

    methods = summary_df["retrieval_method"].tolist()
    colors = [palette.get(m, "#37474f") for m in methods]

    # ---------------- 1. Groundedness by Retrieval Method ----------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bars = ax.bar(methods, summary_df["mean_groundedness"], color=colors, edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_title("1. Answer Groundedness / Faithfulness by Retrieval Method (N=18)", fontweight="bold")
    ax.set_ylabel("Mean Groundedness Score [0, 1]")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    f1 = os.path.join(output_dir, "rag_fig1_groundedness_by_method.png")
    plt.savefig(f1, dpi=300)
    plt.close()
    generated_files.append(f1)

    # ---------------- 2. Context Relevance by Retrieval Method ----------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bars = ax.bar(methods, summary_df["mean_context_relevance"], color=colors, edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_title("2. Context Relevance by Retrieval Method (N=18)", fontweight="bold")
    ax.set_ylabel("Mean Context Relevance [0, 1]")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    f2 = os.path.join(output_dir, "rag_fig2_context_relevance_by_method.png")
    plt.savefig(f2, dpi=300)
    plt.close()
    generated_files.append(f2)

    # ---------------- 3. Answer Relevance by Retrieval Method ----------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bars = ax.bar(methods, summary_df["mean_answer_relevance"], color=colors, edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_title("3. Answer Relevance to User Query Intent (N=18)", fontweight="bold")
    ax.set_ylabel("Mean Answer Relevance [0, 1]")
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    f3 = os.path.join(output_dir, "rag_fig3_answer_relevance_by_method.png")
    plt.savefig(f3, dpi=300)
    plt.close()
    generated_files.append(f3)

    # ---------------- 4. Citation Accuracy by Retrieval Method ----------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bars = ax.bar(methods, summary_df["mean_citation_accuracy"], color=colors, edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_title("4. Citation & Source Attribution Accuracy (N=18)", fontweight="bold")
    ax.set_ylabel("Mean Citation Accuracy [0, 1]")
    ax.set_ylim(0, 1.15)
    ax.grid(axis="y")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    f4 = os.path.join(output_dir, "rag_fig4_citation_accuracy_by_method.png")
    plt.savefig(f4, dpi=300)
    plt.close()
    generated_files.append(f4)

    # ---------------- 5. Hallucination Rate by Retrieval Method ----------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bars = ax.bar(methods, summary_df["mean_hallucination_rate"], color=["#c62828" for _ in methods], edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_title("5. Hallucination Rate (1.0 - Groundedness) by Retrieval Method", fontweight="bold")
    ax.set_ylabel("Mean Hallucination Rate (Lower is Better)")
    ax.set_ylim(0, max(0.4, summary_df["mean_hallucination_rate"].max() * 1.3))
    ax.grid(axis="y")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.01, f"{yval:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    f5 = os.path.join(output_dir, "rag_fig5_hallucination_rate_by_method.png")
    plt.savefig(f5, dpi=300)
    plt.close()
    generated_files.append(f5)

    # ---------------- 6. Generation Latency by Retrieval Method ----------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)
    bars = ax.bar(methods, summary_df["mean_generation_latency_ms"], color="#00838f", edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_title("6. LLM Answer Synthesis Latency (Gemini 2.5 Flash)", fontweight="bold")
    ax.set_ylabel("Mean Generation Latency (ms)")
    ax.grid(axis="y")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + max(10, yval*0.02), f"{yval:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    f6 = os.path.join(output_dir, "rag_fig6_generation_latency_by_method.png")
    plt.savefig(f6, dpi=300)
    plt.close()
    generated_files.append(f6)

    # ---------------- 7. End-to-End Latency Stacked Breakdown ----------------
    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=300)
    ret_lats = summary_df["mean_retrieval_latency_ms"].values
    gen_lats = summary_df["mean_generation_latency_ms"].values

    p1 = ax.bar(methods, ret_lats, label="Retrieval Latency (ms)", color="#1976d2", edgecolor="black", linewidth=0.8, width=0.55)
    p2 = ax.bar(methods, gen_lats, bottom=ret_lats, label="LLM Synthesis Latency (ms)", color="#ab47bc", edgecolor="black", linewidth=0.8, width=0.55)
    ax.set_title("7. End-to-End Latency Breakdown (Retrieval vs Generation)", fontweight="bold")
    ax.set_ylabel("Total Latency (ms)")
    ax.legend(loc="upper left")
    ax.grid(axis="y")
    for i, total in enumerate(ret_lats + gen_lats):
        ax.text(i, total + max(15, total*0.02), f"{total:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xticks(rotation=15, ha="right")
    f7 = os.path.join(output_dir, "rag_fig7_end_to_end_latency_by_method.png")
    plt.savefig(f7, dpi=300)
    plt.close()
    generated_files.append(f7)

    # ---------------- 8. Retrieval MRR vs Composite RAG Quality ----------------
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)
    for _, row in summary_df.iterrows():
        m_name = row["retrieval_method"]
        m_mrr = row.get("retrieval_mrr", 0.6)
        m_rag = row["mean_composite_rag_quality"]
        c = palette.get(m_name, "#37474f")
        ax.scatter([m_mrr], [m_rag], color=c, s=140, edgecolors="black", linewidths=1.2, label=m_name, zorder=5)
        ax.annotate(m_name.replace(" + RAG", ""), (m_mrr, m_rag), textcoords="offset points", xytext=(8, 5), fontsize=8.5, fontweight="bold")
    ax.set_title("8. Retrieval Effectiveness (MRR) vs Composite RAG Quality", fontweight="bold")
    ax.set_xlabel("Retrieval MRR@5")
    ax.set_ylabel("Composite RAG Quality Score")
    ax.grid(True)
    f8 = os.path.join(output_dir, "rag_fig8_retrieval_vs_rag_quality.png")
    plt.savefig(f8, dpi=300)
    plt.close()
    generated_files.append(f8)

    # ---------------- 9. Groundedness vs Context Utilization ----------------
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=300)
    for _, row in summary_df.iterrows():
        m_name = row["retrieval_method"]
        g_val = row["mean_groundedness"]
        u_val = row["mean_context_utilization"]
        c = palette.get(m_name, "#37474f")
        ax.scatter([u_val], [g_val], color=c, s=140, edgecolors="black", linewidths=1.2, label=m_name, zorder=5)
        ax.annotate(m_name.replace(" + RAG", ""), (u_val, g_val), textcoords="offset points", xytext=(8, 5), fontsize=8.5, fontweight="bold")
    ax.set_title("9. Groundedness vs Context Information Utilization", fontweight="bold")
    ax.set_xlabel("Mean Context Utilization [0, 1]")
    ax.set_ylabel("Mean Groundedness [0, 1]")
    ax.grid(True)
    f9 = os.path.join(output_dir, "rag_fig9_groundedness_vs_utilization.png")
    plt.savefig(f9, dpi=300)
    plt.close()
    generated_files.append(f9)

    # ---------------- 10. RAG Quality vs Latency Tradeoff ----------------
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=300)
    for _, row in summary_df.iterrows():
        m_name = row["retrieval_method"]
        e2e = row["mean_end_to_end_latency_ms"]
        rag_q = row["mean_composite_rag_quality"]
        c = palette.get(m_name, "#37474f")
        ax.scatter([e2e], [rag_q], color=c, s=150, edgecolors="black", linewidths=1.2, label=m_name, zorder=5)
        ax.annotate(m_name.replace(" + RAG", ""), (e2e, rag_q), textcoords="offset points", xytext=(8, -8), fontsize=8.5, fontweight="bold")
    ax.set_title("10. RAG Quality vs End-to-End Latency Tradeoff (Pareto Frontier)", fontweight="bold")
    ax.set_xlabel("Mean End-to-End Latency (ms)")
    ax.set_ylabel("Composite RAG Quality Score")
    ax.grid(True)
    f10 = os.path.join(output_dir, "rag_fig10_rag_quality_vs_latency_tradeoff.png")
    plt.savefig(f10, dpi=300)
    plt.close()
    generated_files.append(f10)

    return generated_files
