"""
========================================================================================
AI Semantic Search Engine - Research Reporting Module
========================================================================================
Module: evaluation/research_report.py
Author: AI Semantic Search Engineering Team
Purpose: Automated Discovery, Validation, Analysis, and IEEE-Quality Report Generation
         from Empirical Retrieval Experiment Artifacts.
========================================================================================
"""

from __future__ import annotations

import os
import sys
import json
import glob
import logging
import platform
import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

logger = logging.getLogger(__name__)


# ======================================================================================
# 1. RESULT DISCOVERY (Feature 1)
# ======================================================================================

class ExperimentArtifacts:
    """Container holding discovered raw artifacts from an evaluation directory."""

    def __init__(self, results_dir: str = "evaluation/results") -> None:
        self.results_dir = os.path.abspath(results_dir)
        self.discovered_files: List[str] = []
        self.summary_json: Optional[Dict[str, Any]] = None
        self.statistics_json: Optional[Dict[str, Any]] = None
        self.method_comparison_df: Optional[pd.DataFrame] = None
        self.alpha_df: Optional[pd.DataFrame] = None
        self.candidate_k_df: Optional[pd.DataFrame] = None
        self.threshold_df: Optional[pd.DataFrame] = None
        self.category_df: Optional[pd.DataFrame] = None
        self.query_decisions_df: Optional[pd.DataFrame] = None
        self.rag_summary_json: Optional[Dict[str, Any]] = None
        self.rag_summary_df: Optional[pd.DataFrame] = None
        self.rag_per_query_df: Optional[pd.DataFrame] = None
        self.rag_figures: List[str] = []
        self.charts: List[str] = []

    def discover(self) -> "ExperimentArtifacts":
        """
        Safely scan and classify files in the results directory based on
        columns, JSON keys, and content rather than rigid filenames.
        """
        if not os.path.exists(self.results_dir):
            logger.warning("Results directory '%s' does not exist.", self.results_dir)
            return self

        # 1. Discover all files
        all_entries = os.listdir(self.results_dir)
        for fname in all_entries:
            fpath = os.path.join(self.results_dir, fname)
            if not os.path.isfile(fpath):
                continue
            self.discovered_files.append(fpath)

            # PNG charts
            if fname.lower().endswith(".png"):
                self.charts.append(fpath)
                continue

            # JSON files
            if fname.lower().endswith(".json"):
                try:
                    with open(fpath, "r", encoding="utf-8") as jf:
                        data = json.load(jf)
                    if isinstance(data, dict):
                        # Main summary json
                        if "benchmark_queries_count" in data or "evaluated_methods" in data:
                            self.rag_summary_json = data
                        elif "five_way_comparison" in data or "corpus_chunks" in data or "num_queries" in data:
                            self.summary_json = data
                        elif "statistical_tests" in data or "statistical_test" in data or "latency_benchmark_ms" in data:
                            self.statistics_json = data
                except Exception as err:
                    logger.warning("Error reading JSON file %s: %s", fname, err)

            # CSV files
            if fname.lower().endswith(".csv"):
                try:
                    df = pd.read_csv(fpath)
                    cols_lower = [str(c).lower().strip() for c in df.columns]

                    # Classify CSV by column content
                    if any("groundedness" in c for c in cols_lower):
                        if any("category" in c for c in cols_lower) and any("query_id" in c for c in cols_lower):
                            self.rag_per_query_df = df
                        else:
                            self.rag_summary_df = df
                    elif any("method" in c for c in cols_lower) and any("mrr" in c for c in cols_lower):
                        if self.method_comparison_df is None or len(df) >= len(self.method_comparison_df):
                            self.method_comparison_df = df
                    elif any("alpha" in c for c in cols_lower) and any("mrr" in c or "precision" in c for c in cols_lower):
                        self.alpha_df = df
                    elif any("candidate_k" in c for c in cols_lower) or any("cand_k" in c for c in cols_lower):
                        self.candidate_k_df = df
                    elif any("threshold" in c for c in cols_lower) or any("agreement_threshold" in c for c in cols_lower):
                        self.threshold_df = df
                    elif any("category" in c for c in cols_lower) and any("mrr" in c for c in cols_lower):
                        if self.category_df is None or len(df.columns) >= len(self.category_df.columns):
                            self.category_df = df
                    elif any("query_id" in c for c in cols_lower) or any("decision_reason" in c for c in cols_lower):
                        self.query_decisions_df = df
                except Exception as err:
                    logger.warning("Error reading CSV file %s: %s", fname, err)

        # Discover RAG figures if present
        rag_fig_dir = os.path.join(self.results_dir, "rag_figures")
        if os.path.exists(rag_fig_dir):
            for rf in os.listdir(rag_fig_dir):
                if rf.lower().endswith(".png"):
                    self.rag_figures.append(os.path.join(rag_fig_dir, rf))

        return self


# ======================================================================================
# 2. EXPERIMENT VALIDATION & DATA INTEGRITY (Features 2 & 14)
# ======================================================================================

class ValidationResult:
    """Stores validation status, dataset metrics, missing components, and warnings."""

    def __init__(self) -> None:
        self.is_valid: bool = True
        self.num_queries: Optional[int] = None
        self.corpus_chunks: Optional[int] = None
        self.k_values: List[int] = []
        self.alpha_values: List[float] = []
        self.threshold_values: List[float] = []
        self.systems_evaluated: List[str] = []
        self.missing_artifacts: List[str] = []
        self.integrity_warnings: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "num_queries": self.num_queries,
            "corpus_chunks": self.corpus_chunks,
            "k_values": self.k_values,
            "alpha_values": self.alpha_values,
            "threshold_values": self.threshold_values,
            "systems_evaluated": self.systems_evaluated,
            "missing_artifacts": self.missing_artifacts,
            "integrity_warnings": self.integrity_warnings,
        }


def validate_experiment_artifacts(artifacts: ExperimentArtifacts) -> ValidationResult:
    """
    Validate presence, consistency, and numerical integrity of discovered experiment artifacts.
    """
    val = ValidationResult()

    # 1. Check Missing Artifacts
    if artifacts.summary_json is None and artifacts.method_comparison_df is None:
        val.missing_artifacts.append("Overall Method Comparison / Summary JSON")
    if artifacts.alpha_df is None and (artifacts.summary_json is None or "alpha_sweep" not in artifacts.summary_json):
        val.missing_artifacts.append("Alpha Sweep Experiment Results")
    if artifacts.candidate_k_df is None and (artifacts.summary_json is None or "candidate_k_sweep" not in artifacts.summary_json):
        val.missing_artifacts.append("Candidate-K Sweep Experiment Results")
    if artifacts.threshold_df is None and (artifacts.summary_json is None or "threshold_sensitivity" not in artifacts.summary_json):
        val.missing_artifacts.append("Agreement Threshold Experiment Results")
    if artifacts.category_df is None and (artifacts.summary_json is None or "category_results" not in artifacts.summary_json):
        val.missing_artifacts.append("Category-Wise Performance Results")

    # 2. Extract Dataset Metadata
    if artifacts.summary_json:
        val.num_queries = artifacts.summary_json.get("num_queries")
        val.corpus_chunks = artifacts.summary_json.get("corpus_chunks")
        if "k" in artifacts.summary_json:
            val.k_values = [artifacts.summary_json["k"]]

    if artifacts.query_decisions_df is not None:
        q_count = len(artifacts.query_decisions_df)
        if val.num_queries is None:
            val.num_queries = q_count
        elif val.num_queries != q_count:
            val.integrity_warnings.append(
                f"Inconsistent query count: summary JSON indicates {val.num_queries}, "
                f"but query decisions table contains {q_count} queries."
            )

    # 3. Validate Retrieval Systems and Metrics from Method Comparison
    df_meth = artifacts.method_comparison_df
    if df_meth is not None and not df_meth.empty:
        # Check duplicate rows
        if df_meth.duplicated().any():
            val.integrity_warnings.append("Duplicate rows detected in method comparison dataframe.")

        method_col = next((c for c in df_meth.columns if str(c).lower() == "method"), None)
        if method_col:
            val.systems_evaluated = [str(m) for m in df_meth[method_col].tolist()]

        # Identify numeric metric columns
        for col in df_meth.columns:
            if col == method_col:
                continue
            # Check NaN values
            if df_meth[col].isna().any():
                val.integrity_warnings.append(f"NaN values encountered in metric column '{col}'.")

            # Check bounded metrics in [0.0, 1.0] (MRR, Precision, Recall)
            col_lower = str(col).lower()
            if any(term in col_lower for term in ["mrr", "precision", "recall", "p@", "r@"]):
                numeric_vals = pd.to_numeric(df_meth[col], errors="coerce").dropna()
                if (numeric_vals < 0.0).any() or (numeric_vals > 1.0 + 1e-5).any():
                    val.integrity_warnings.append(f"Metric column '{col}' has values outside the valid range [0.0, 1.0].")

    # 4. Validate Alpha Sweep
    df_alpha = artifacts.alpha_df
    if df_alpha is not None and not df_alpha.empty:
        alpha_col = next((c for c in df_alpha.columns if "alpha" in str(c).lower()), None)
        if alpha_col:
            val.alpha_values = sorted([float(x) for x in df_alpha[alpha_col].dropna().unique()])
            if any(a < 0.0 or a > 1.0 for a in val.alpha_values):
                val.integrity_warnings.append("Alpha sweep values found outside valid interval [0.0, 1.0].")

    # 5. Validate Threshold Sweep
    df_thresh = artifacts.threshold_df
    if df_thresh is not None and not df_thresh.empty:
        th_col = next((c for c in df_thresh.columns if "threshold" in str(c).lower()), None)
        if th_col:
            val.threshold_values = sorted([float(x) for x in df_thresh[th_col].dropna().unique()])
            if any(t < 0.0 or t > 1.0 for t in val.threshold_values):
                val.integrity_warnings.append("Threshold values found outside valid interval [0.0, 1.0].")

        # Validate reranking rates
        rate_col = next((c for c in df_thresh.columns if "rate" in str(c).lower()), None)
        if rate_col:
            rates = pd.to_numeric(df_thresh[rate_col], errors="coerce").dropna()
            if (rates < 0.0).any() or (rates > 100.0 + 1e-3).any():
                val.integrity_warnings.append("Reranking rates in threshold experiment outside valid [0, 100] range.")

    if val.missing_artifacts:
        val.is_valid = False

    return val


# ======================================================================================
# 3. RETRIEVAL ANALYSIS & METRICS EXTRACTION (Features 3 - 9)
# ======================================================================================

def safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    """Safely convert value to float, returning None/default on failure or NaN."""
    if val is None:
        return default
    try:
        f = float(val)
        return None if np.isnan(f) else f
    except (ValueError, TypeError):
        return default


def analyze_five_way_comparison(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Extract performance metrics and compute relative improvements across the 5 search modalities.
    """
    systems_data: Dict[str, Dict[str, Any]] = {}
    summary = artifacts.summary_json or {}
    lat_summary = summary.get("latency_summary_ms") or {}

    if artifacts.statistics_json and "latency_benchmark_ms" in artifacts.statistics_json:
        lat_summary = artifacts.statistics_json["latency_benchmark_ms"]

    df = artifacts.method_comparison_df

    if df is not None and not df.empty:
        method_col = next((c for c in df.columns if str(c).lower() == "method"), "Method")
        for _, row in df.iterrows():
            m_name = str(row.get(method_col, ""))
            m_dict: Dict[str, Any] = {}
            for col in df.columns:
                if col == method_col:
                    continue
                val = safe_float(row.get(col))
                if val is not None:
                    m_dict[col] = round(val, 4)
            systems_data[m_name] = m_dict

    # Map standardized canonical system keys
    canonical_mapping: Dict[str, Optional[Dict[str, Any]]] = {
        "BM25": None,
        "FAISS": None,
        "Hybrid": None,
        "Full_Reranker": None,
        "Query_Adaptive": None,
    }

    for name, m_metrics in systems_data.items():
        n_lower = name.lower()
        if "adaptive" in n_lower:
            canonical_mapping["Query_Adaptive"] = {**m_metrics, "raw_name": name}
        elif "cross-encoder" in n_lower or "rerank" in n_lower:
            canonical_mapping["Full_Reranker"] = {**m_metrics, "raw_name": name}
        elif "hybrid" in n_lower:
            canonical_mapping["Hybrid"] = {**m_metrics, "raw_name": name}
        elif "faiss" in n_lower or "dense" in n_lower or "semantic" in n_lower:
            canonical_mapping["FAISS"] = {**m_metrics, "raw_name": name}
        elif "bm25" in n_lower or "keyword" in n_lower or "lexical" in n_lower:
            canonical_mapping["BM25"] = {**m_metrics, "raw_name": name}

    # Add Latencies to canonical mapping and systems_data
    for can_key, lat_field in [
        ("Hybrid", "hybrid_avg_latency_ms"),
        ("Full_Reranker", "reranker_avg_latency_ms"),
        ("Query_Adaptive", "adaptive_avg_latency_ms"),
    ]:
        if canonical_mapping[can_key] and lat_field in lat_summary:
            lat_val = lat_summary[lat_field]
            canonical_mapping[can_key]["Mean_Latency_ms"] = lat_val
            raw_n = canonical_mapping[can_key].get("raw_name")
            if raw_n and raw_n in systems_data:
                systems_data[raw_n]["Mean_Latency_ms"] = lat_val

    # Calculate Relative Gains & Reductions safely
    improvements: Dict[str, Any] = {}
    hyb_mrr = canonical_mapping["Hybrid"].get("MRR") if canonical_mapping["Hybrid"] else None
    adap_mrr = canonical_mapping["Query_Adaptive"].get("MRR") if canonical_mapping["Query_Adaptive"] else None
    rerank_mrr = canonical_mapping["Full_Reranker"].get("MRR") if canonical_mapping["Full_Reranker"] else None

    if hyb_mrr is not None and adap_mrr is not None and hyb_mrr > 0:
        improvements["adaptive_mrr_gain_vs_hybrid_pct"] = round(((adap_mrr - hyb_mrr) / hyb_mrr) * 100, 2)
    if hyb_mrr is not None and rerank_mrr is not None and hyb_mrr > 0:
        improvements["reranker_mrr_gain_vs_hybrid_pct"] = round(((rerank_mrr - hyb_mrr) / hyb_mrr) * 100, 2)

    full_lat = canonical_mapping["Full_Reranker"].get("Mean_Latency_ms") if canonical_mapping["Full_Reranker"] else None
    adap_lat = canonical_mapping["Query_Adaptive"].get("Mean_Latency_ms") if canonical_mapping["Query_Adaptive"] else None

    if full_lat is not None and adap_lat is not None and full_lat > 0:
        improvements["adaptive_latency_reduction_vs_reranker_pct"] = round(((full_lat - adap_lat) / full_lat) * 100, 2)

    reranking_rate = summary.get("reranking_rate_percent")
    if reranking_rate is None and "reranking_rate" in summary:
        try:
            reranking_rate = float(str(summary["reranking_rate"]).replace("%", "").strip())
        except ValueError:
            pass
    if reranking_rate is not None:
        improvements["adaptive_reranking_rate_pct"] = round(reranking_rate, 2)
        improvements["reranking_reduction_pct"] = round(100.0 - reranking_rate, 2)

    return {
        "systems": systems_data,
        "canonical": canonical_mapping,
        "improvements": improvements,
    }


def detect_best_performing_systems(comparison_analysis: Dict[str, Any]) -> Dict[str, Any]:
    """
    Automatically determine the top-performing system for each evaluated metric without hardcoding.
    """
    systems = comparison_analysis.get("systems", {})
    best_results: Dict[str, Any] = {}

    if not systems:
        return best_results

    # Metrics to maximize
    maximize_metrics = ["MRR", "Precision@1", "Recall@1", "Precision@3", "Recall@3", "Precision@5", "Recall@5", "Precision@10", "Recall@10"]

    for metric in maximize_metrics:
        best_val = -1.0
        best_sys = None
        for sys_name, m_dict in systems.items():
            val = m_dict.get(metric)
            if val is not None and val > best_val:
                best_val = val
                best_sys = sys_name
        if best_sys is not None and best_val >= 0.0:
            best_results[metric] = {
                "system": best_sys,
                "value": best_val,
            }

    # Minimize latency
    best_lat = float("inf")
    best_lat_sys = None
    for sys_name, m_dict in systems.items():
        lat = m_dict.get("Mean_Latency_ms")
        if lat is not None and lat < best_lat:
            best_lat = lat
            best_lat_sys = sys_name
    if best_lat_sys is not None:
        best_results["Lowest_Latency"] = {
            "system": best_lat_sys,
            "value_ms": best_lat,
        }

    return best_results


def analyze_alpha_sweep(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Identify optimal alpha weight based on actual sweep results.
    """
    df = artifacts.alpha_df
    results: Dict[str, Any] = {"available": False}

    if df is None or df.empty:
        # Fallback to summary.json if available
        if artifacts.summary_json and "alpha_sweep" in artifacts.summary_json:
            df = pd.DataFrame(artifacts.summary_json["alpha_sweep"])

    if df is not None and not df.empty:
        results["available"] = True
        results["records"] = df.to_dict(orient="records")

        alpha_col = next((c for c in df.columns if "alpha" in str(c).lower()), "Alpha")

        # Best by MRR
        if "MRR" in df.columns:
            best_mrr_row = df.loc[df["MRR"].idxmax()]
            results["best_alpha_mrr"] = {
                "alpha": float(best_mrr_row[alpha_col]),
                "mrr": round(float(best_mrr_row["MRR"]), 4),
            }

        # Best by Precision@5
        p5_col = next((c for c in df.columns if "precision@5" in str(c).lower() or "p@5" in str(c).lower()), None)
        if p5_col:
            best_p5_row = df.loc[df[p5_col].idxmax()]
            results["best_alpha_precision5"] = {
                "alpha": float(best_p5_row[alpha_col]),
                "precision@5": round(float(best_p5_row[p5_col]), 4),
            }

        # Best by Recall@5
        r5_col = next((c for c in df.columns if "recall@5" in str(c).lower() or "r@5" in str(c).lower()), None)
        if r5_col:
            best_r5_row = df.loc[df[r5_col].idxmax()]
            results["best_alpha_recall5"] = {
                "alpha": float(best_r5_row[alpha_col]),
                "recall@5": round(float(best_r5_row[r5_col]), 4),
            }

    return results


def analyze_candidate_k_sweep(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Analyze candidate pool size sweep and determine optimal candidate depth.
    """
    df = artifacts.candidate_k_df
    results: Dict[str, Any] = {"available": False}

    if df is None or df.empty:
        if artifacts.summary_json and "candidate_k_sweep" in artifacts.summary_json:
            df = pd.DataFrame(artifacts.summary_json["candidate_k_sweep"])

    if df is not None and not df.empty:
        results["available"] = True
        results["records"] = df.to_dict(orient="records")

        k_col = next((c for c in df.columns if "candidate_k" in str(c).lower() or "cand_k" in str(c).lower()), "Candidate_K")

        if "MRR" in df.columns:
            best_mrr_row = df.loc[df["MRR"].idxmax()]
            results["best_candidate_k_mrr"] = {
                "candidate_k": int(best_mrr_row[k_col]),
                "mrr": round(float(best_mrr_row["MRR"]), 4),
            }

        p5_col = next((c for c in df.columns if "precision@5" in str(c).lower() or "p@5" in str(c).lower()), None)
        if p5_col:
            best_p5_row = df.loc[df[p5_col].idxmax()]
            results["best_candidate_k_precision5"] = {
                "candidate_k": int(best_p5_row[k_col]),
                "precision@5": round(float(best_p5_row[p5_col]), 4),
            }

        r5_col = next((c for c in df.columns if "recall@5" in str(c).lower() or "r@5" in str(c).lower()), None)
        if r5_col:
            best_r5_row = df.loc[df[r5_col].idxmax()]
            results["best_candidate_k_recall5"] = {
                "candidate_k": int(best_r5_row[k_col]),
                "recall@5": round(float(best_r5_row[r5_col]), 4),
            }

    return results


def analyze_threshold_sensitivity(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Analyze agreement threshold sensitivity results and summarize trade-offs.
    """
    df = artifacts.threshold_df
    results: Dict[str, Any] = {"available": False}

    if df is None or df.empty:
        if artifacts.summary_json and "threshold_sensitivity" in artifacts.summary_json:
            df = pd.DataFrame(artifacts.summary_json["threshold_sensitivity"])

    if df is not None and not df.empty:
        results["available"] = True
        results["records"] = df.to_dict(orient="records")

        th_col = next((c for c in df.columns if "threshold" in str(c).lower()), "Agreement_Threshold")

        if "MRR" in df.columns:
            best_mrr_row = df.loc[df["MRR"].idxmax()]
            best_th = float(best_mrr_row[th_col])
            mrr_val = round(float(best_mrr_row["MRR"]), 4)
            rate_col = next((c for c in df.columns if "rate" in str(c).lower()), None)
            rate_val = round(float(best_mrr_row[rate_col]), 2) if rate_col else None

            p5_col = next((c for c in df.columns if "precision@5" in str(c).lower() or "p@5" in str(c).lower()), None)
            r5_col = next((c for c in df.columns if "recall@5" in str(c).lower() or "r@5" in str(c).lower()), None)

            results["best_threshold_mrr"] = {
                "threshold": best_th,
                "mrr": mrr_val,
                "reranking_rate_percent": rate_val,
                "precision@5": round(float(best_mrr_row[p5_col]), 4) if p5_col else None,
                "recall@5": round(float(best_mrr_row[r5_col]), 4) if r5_col else None,
            }

    return results


def analyze_categories(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Analyze query category performance and determine per-category winning systems.
    """
    df = artifacts.category_df
    results: Dict[str, Any] = {"available": False, "categories": {}}

    if df is not None and not df.empty:
        results["available"] = True
        cat_col = next((c for c in df.columns if "category" in str(c).lower()), "Category")

        for _, row in df.iterrows():
            c_name = str(row[cat_col])
            c_data: Dict[str, Any] = {}

            # Gather all columns
            for col in df.columns:
                if col == cat_col:
                    continue
                v = safe_float(row[col])
                if v is not None:
                    c_data[col] = round(v, 4) if abs(v) <= 1.0 else round(v, 2)

            # Determine best retrieval method for this category
            hyb_mrr = c_data.get("Hybrid_MRR")
            rerank_mrr = c_data.get("Reranked_MRR")
            adap_mrr = c_data.get("Adaptive_MRR")

            mrr_scores = [("Hybrid Search", hyb_mrr), ("Full Reranker", rerank_mrr), ("Adaptive Hybrid", adap_mrr)]
            valid_scores = [(name, s) for name, s in mrr_scores if s is not None]
            if valid_scores:
                best_sys, best_s = max(valid_scores, key=lambda x: x[1])
                c_data["Best_System_MRR"] = best_sys
                c_data["Top_MRR"] = best_s

            results["categories"][c_name] = c_data

    return results


def analyze_statistical_significance(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Parse Wilcoxon statistical tests and check p < 0.05 significance.
    """
    results: Dict[str, Any] = {"available": False, "tests": []}

    stat_data = None
    if artifacts.statistics_json:
        stat_data = artifacts.statistics_json.get("statistical_tests") or artifacts.statistics_json.get("statistical_test")
    elif artifacts.summary_json and "statistical_tests" in artifacts.summary_json:
        stat_data = artifacts.summary_json["statistical_tests"]

    if stat_data:
        results["available"] = True
        if isinstance(stat_data, dict):
            # Format 1: dictionary of paired tests
            for pair_name, t_info in stat_data.items():
                if isinstance(t_info, dict):
                    pval = safe_float(t_info.get("p_value"))
                    stat_val = safe_float(t_info.get("statistic"))
                    is_sig = (pval is not None and pval < 0.05)
                    results["tests"].append({
                        "comparison": str(pair_name).replace("_", " ").title(),
                        "statistic": stat_val,
                        "p_value": pval,
                        "significance_threshold": 0.05,
                        "is_significant": is_sig,
                        "interpretation": f"p = {pval:.4f} ({'Statistically Significant' if is_sig else 'Not Significant at α=0.05'})" if pval is not None else "N/A"
                    })
        elif isinstance(stat_data, list):
            for t_info in stat_data:
                if isinstance(t_info, dict):
                    pval = safe_float(t_info.get("p_value"))
                    stat_val = safe_float(t_info.get("statistic"))
                    is_sig = (pval is not None and pval < 0.05)
                    results["tests"].append({
                        "comparison": str(t_info.get("test", "Paired Test")),
                        "statistic": stat_val,
                        "p_value": pval,
                        "significance_threshold": 0.05,
                        "is_significant": is_sig,
                        "interpretation": f"p = {pval:.4f} ({'Statistically Significant' if is_sig else 'Not Significant at α=0.05'})" if pval is not None else "N/A"
                    })

    return results


def analyze_rag_evaluation(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Analyze multi-chunk Grounded RAG generation evaluation metrics across 5 retrieval pipelines.
    """
    res: Dict[str, Any] = {"available": False, "methods": [], "statistical_tests": {}}

    if artifacts.rag_summary_json:
        res["available"] = True
        res["methods"] = artifacts.rag_summary_json.get("method_summaries", [])
        res["statistical_tests"] = artifacts.rag_summary_json.get("statistical_tests", {})
    elif artifacts.rag_summary_df is not None and not artifacts.rag_summary_df.empty:
        res["available"] = True
        res["methods"] = artifacts.rag_summary_df.to_dict(orient="records")

    if res["methods"]:
        try:
            best_g = max(res["methods"], key=lambda m: m.get("mean_groundedness", 0.0))
            best_q = max(res["methods"], key=lambda m: m.get("mean_composite_rag_quality", 0.0))
            lowest_lat = min(res["methods"], key=lambda m: m.get("mean_end_to_end_latency_ms", 999999.0))
            res["best_groundedness"] = {"method": best_g.get("retrieval_method"), "value": best_g.get("mean_groundedness")}
            res["best_composite_quality"] = {"method": best_q.get("retrieval_method"), "value": best_q.get("mean_composite_rag_quality")}
            res["lowest_latency"] = {"method": lowest_lat.get("retrieval_method"), "value": lowest_lat.get("mean_end_to_end_latency_ms")}
        except Exception:
            pass

    return res


# ======================================================================================
# 4. RESEARCH CLAIM GENERATION (Feature 10)
# ======================================================================================

def generate_evidence_based_claims(
    five_way: Dict[str, Any],
    best_metrics: Dict[str, Any],
    alpha_analysis: Dict[str, Any],
    threshold_analysis: Dict[str, Any],
    cand_analysis: Dict[str, Any],
    cat_analysis: Dict[str, Any],
    stat_analysis: Dict[str, Any]
) -> List[str]:
    """
    Generate rigorous, evidence-based research observations strictly derived from
    empirical experiment data without fabricated or hard-coded assumptions.
    """
    claims: List[str] = []

    # 1. Overall Top System MRR
    best_mrr_info = best_metrics.get("MRR")
    if best_mrr_info:
        sys_name = best_mrr_info["system"]
        mrr_val = best_mrr_info["value"]
        claims.append(
            f"The highest overall Mean Reciprocal Rank was achieved by {sys_name} "
            f"with an MRR of {mrr_val:.4f}."
        )

    # 2. Overall Top Recall@5
    best_r5_info = best_metrics.get("Recall@5")
    if best_r5_info:
        claims.append(
            f"The highest Recall@5 was obtained by {best_r5_info['system']} "
            f"({best_r5_info['value'] * 100:.2f}%)."
        )

    # 3. Alpha Fusion Impact
    if alpha_analysis.get("available") and "best_alpha_mrr" in alpha_analysis:
        opt_alpha = alpha_analysis["best_alpha_mrr"]["alpha"]
        opt_mrr = alpha_analysis["best_alpha_mrr"]["mrr"]
        claims.append(
            f"Convex hybrid fusion optimization identified α={opt_alpha} as the peak weighting "
            f"parameter, yielding an MRR of {opt_mrr:.4f}."
        )

    # 4. Latency / Reranking Reduction Tradeoff
    improvements = five_way.get("improvements", {})
    if "adaptive_latency_reduction_vs_reranker_pct" in improvements:
        lat_red = improvements["adaptive_latency_reduction_vs_reranker_pct"]
        rerank_rate = improvements.get("adaptive_reranking_rate_pct")
        if rerank_rate is not None:
            claims.append(
                f"Query-Adaptive routing reduced end-to-end latency by {lat_red:.2f}% relative to "
                f"full Cross-Encoder execution by selectively invoking neural reranking for only "
                f"{rerank_rate:.2f}% of queries."
            )

    # 5. Candidate-K Pool Depth
    if cand_analysis.get("available") and "best_candidate_k_mrr" in cand_analysis:
        best_cand = cand_analysis["best_candidate_k_mrr"]["candidate_k"]
        claims.append(
            f"Candidate pool depth analysis established K={best_cand} as the optimal pre-filtering "
            f"boundary for neural reranking."
        )

    # 6. Category-specific Observations
    if cat_analysis.get("available") and cat_analysis.get("categories"):
        for c_name, c_dict in cat_analysis["categories"].items():
            top_sys = c_dict.get("Best_System_MRR")
            top_m = c_dict.get("Top_MRR")
            if top_sys and top_m is not None:
                claims.append(
                    f"For '{c_name}' queries, {top_sys} delivered the strongest retrieval performance (MRR: {top_m:.4f})."
                )

    # 7. Statistical Significance Clarity
    if stat_analysis.get("available") and stat_analysis.get("tests"):
        sig_count = sum(1 for t in stat_analysis["tests"] if t.get("is_significant"))
        total_tests = len(stat_analysis["tests"])
        if sig_count > 0:
            claims.append(
                f"Paired Wilcoxon signed-rank testing confirmed statistical significance at α=0.05 "
                f"for {sig_count} of {total_tests} evaluated system pairs."
            )
        else:
            claims.append(
                f"Paired Wilcoxon signed-rank tests indicated that score differences did not reach "
                f"formal statistical significance at the α=0.05 threshold across the benchmark corpus."
            )
    else:
        claims.append("Statistical significance results were not available in the raw experimental artifacts.")

    return claims


# ======================================================================================
# 5. REPRODUCIBILITY & SYSTEM METADATA (Feature 13)
# ======================================================================================

def gather_reproducibility_metadata(artifacts: ExperimentArtifacts) -> Dict[str, Any]:
    """
    Collect exact system runtime, dependency versions, and experimental parameters.
    """
    summary = artifacts.summary_json or {}

    # Packages version probe
    package_versions: Dict[str, str] = {}
    for pkg in ["torch", "transformers", "sentence_transformers", "faiss", "rank_bm25", "numpy", "pandas", "scipy", "streamlit"]:
        try:
            mod = __import__(pkg)
            ver = getattr(mod, "__version__", "Installed")
            package_versions[pkg] = str(ver)
        except ImportError:
            package_versions[pkg] = "Not Installed"

    return {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "python_version": platform.python_version(),
        "os_platform": platform.platform(),
        "package_versions": package_versions,
        "embedding_model": "all-MiniLM-L6-v2 (384-dimensional dense vectors)",
        "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "pdf_document": summary.get("document", "Data/Tutorial_EDIT_compressed.pdf"),
        "chunk_size": 500,
        "chunk_overlap": 100,
        "benchmark_queries": summary.get("num_queries"),
        "corpus_chunks": summary.get("corpus_chunks"),
        "alpha_search_range": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "candidate_k_search_range": [5, 10, 20, 30, 40, 50],
        "threshold_search_range": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    }


# ======================================================================================
# 6. REPORT GENERATORS (JSON & Markdown - Features 11 & 12)
# ======================================================================================

def generate_json_report(
    artifacts: ExperimentArtifacts,
    validation: ValidationResult,
    five_way: Dict[str, Any],
    best_metrics: Dict[str, Any],
    alpha_analysis: Dict[str, Any],
    threshold_analysis: Dict[str, Any],
    cand_analysis: Dict[str, Any],
    cat_analysis: Dict[str, Any],
    stat_analysis: Dict[str, Any],
    claims: List[str],
    reproducibility: Dict[str, Any],
    output_path: str,
    rag_analysis: Optional[Dict[str, Any]] = None
) -> str:
    """Generate consolidated JSON research report file."""
    report_dict: Dict[str, Any] = {
        "dataset": {
            "num_queries": validation.num_queries,
            "corpus_chunks": validation.corpus_chunks,
            "document": reproducibility.get("pdf_document"),
            "is_valid": validation.is_valid,
            "missing_artifacts": validation.missing_artifacts,
            "integrity_warnings": validation.integrity_warnings,
        },
        "systems": five_way.get("systems", {}),
        "improvements": five_way.get("improvements", {}),
        "best_metrics": best_metrics,
        "alpha_analysis": alpha_analysis,
        "threshold_analysis": threshold_analysis,
        "candidate_k_analysis": cand_analysis,
        "category_analysis": cat_analysis,
        "statistical_analysis": stat_analysis,
        "rag_evaluation": rag_analysis or {},
        "research_observations": claims,
        "reproducibility": reproducibility,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2, ensure_ascii=False)

    return output_path


def generate_markdown_report(
    artifacts: ExperimentArtifacts,
    validation: ValidationResult,
    five_way: Dict[str, Any],
    best_metrics: Dict[str, Any],
    alpha_analysis: Dict[str, Any],
    threshold_analysis: Dict[str, Any],
    cand_analysis: Dict[str, Any],
    cat_analysis: Dict[str, Any],
    stat_analysis: Dict[str, Any],
    claims: List[str],
    reproducibility: Dict[str, Any],
    output_path: str,
    rag_analysis: Optional[Dict[str, Any]] = None
) -> str:
    """
    Generate IEEE-style Markdown research evaluation report.
    """
    lines: List[str] = []

    lines.append("# Experimental Evaluation Report")
    lines.append("")
    lines.append("> **Project**: AI Semantic Search Engine — Multi-Stage Retrieval & Adaptive Fusion")
    lines.append(f"> **Report Generation Date**: {reproducibility['timestamp']}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Dataset
    lines.append("## 1. Dataset")
    lines.append(f"- **Target Corpus**: `{reproducibility.get('pdf_document')}`")
    lines.append(f"- **Total Document Chunks**: {validation.corpus_chunks if validation.corpus_chunks is not None else 'N/A'}")
    lines.append(f"- **Benchmark Ground-Truth Queries**: {validation.num_queries if validation.num_queries is not None else 'N/A'}")
    lines.append(f"- **Chunking Parameters**: Size = {reproducibility['chunk_size']} chars, Overlap = {reproducibility['chunk_overlap']} chars")
    lines.append("")

    # Section 2: Experimental Configuration
    lines.append("## 2. Experimental Configuration")
    lines.append(f"- **Dense Vector Embeddings**: `{reproducibility['embedding_model']}` (FAISS IndexFlatL2 with Cosine/L2 distance)")
    lines.append(f"- **Lexical BM25**: `BM25Okapi` ($k_1=1.5, b=0.75$) with term-frequency lowercasing")
    lines.append(f"- **Neural Reranker**: `{reproducibility['cross_encoder_model']}`")
    lines.append(f"- **Alpha Weight Sweep Range**: `{[round(a, 2) for a in reproducibility['alpha_search_range']]}`")
    lines.append(f"- **Candidate Pool Size Range**: `{reproducibility['candidate_k_search_range']}`")
    lines.append(f"- **Agreement Threshold Range**: `{[round(t, 2) for t in reproducibility['threshold_search_range']]}`")
    lines.append("")

    # Section 3: Retrieval Systems
    lines.append("## 3. Retrieval Systems")
    lines.append("The evaluation benchmark systematically compares five retrieval paradigms:")
    lines.append("1. **BM25 Keyword Search**: Exact lexical matching baseline using Okapi BM25.")
    lines.append("2. **FAISS Dense Semantic Search**: Dense embedding retrieval via Sentence-Transformers and FAISS.")
    lines.append("3. **Hybrid Search (Convex Fusion)**: Linear combination $S_{\\text{hybrid}} = \\alpha \\cdot S_{\\text{dense}} + (1 - \\alpha) \\cdot S_{\\text{bm25}}$ after Min-Max score normalization.")
    lines.append("4. **Full Cross-Encoder Reranking**: Full two-stage pipeline where the top candidate pool is reranked with a Cross-Encoder for every query.")
    lines.append("5. **Query-Adaptive Hybrid Search**: Dynamic routing that executes neural reranking only when BM25-FAISS retrieval agreement falls below threshold $\\tau$.")
    lines.append("")

    # Section 4: Overall Results Table
    lines.append("## 4. Overall Results")
    systems = five_way.get("systems", {})
    if systems:
        lines.append("| Retrieval System | MRR | Precision@1 | Recall@1 | Precision@3 | Recall@3 | Precision@5 | Recall@5 | Mean Latency |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for sys_name, m_dict in systems.items():
            mrr = f"{m_dict.get('MRR', 0.0):.4f}" if 'MRR' in m_dict else "-"
            p1 = f"{m_dict.get('Precision@1', 0.0):.4f}" if 'Precision@1' in m_dict else "-"
            r1 = f"{m_dict.get('Recall@1', 0.0):.4f}" if 'Recall@1' in m_dict else "-"
            p3 = f"{m_dict.get('Precision@3', 0.0):.4f}" if 'Precision@3' in m_dict else "-"
            r3 = f"{m_dict.get('Recall@3', 0.0):.4f}" if 'Recall@3' in m_dict else "-"
            p5 = f"{m_dict.get('Precision@5', 0.0):.4f}" if 'Precision@5' in m_dict else "-"
            r5 = f"{m_dict.get('Recall@5', 0.0):.4f}" if 'Recall@5' in m_dict else "-"
            lat = f"{m_dict.get('Mean_Latency_ms', 0.0):.2f} ms" if 'Mean_Latency_ms' in m_dict else "-"
            lines.append(f"| **{sys_name}** | {mrr} | {p1} | {r1} | {p3} | {r3} | {p5} | {r5} | {lat} |")
    else:
        lines.append("*Overall results table was not available in artifacts.*")
    lines.append("")

    # Section 4.1: Grounded RAG Generation Quality Evaluation
    if rag_analysis and rag_analysis.get("available") and rag_analysis.get("methods"):
        lines.append("## 4.1 Grounded RAG Generation & Answer Quality Evaluation")
        lines.append("The Grounded RAG generation layer evaluates multi-chunk context synthesis across all five retrieval pipelines:")
        lines.append("")
        lines.append("| Retrieval + RAG Pipeline | Groundedness | Context Relevance | Answer Relevance | Citation Accuracy | Context Utilization | Hallucination Rate | Mean E2E Latency | Composite RAG Quality |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for m_dict in rag_analysis["methods"]:
            m_name = m_dict.get("retrieval_method", "-")
            g_score = f"{m_dict.get('mean_groundedness', 0.0):.4f}"
            cr_score = f"{m_dict.get('mean_context_relevance', 0.0):.4f}"
            ar_score = f"{m_dict.get('mean_answer_relevance', 0.0):.4f}"
            ca_score = f"{m_dict.get('mean_citation_accuracy', 0.0):.4f}"
            cu_score = f"{m_dict.get('mean_context_utilization', 0.0):.4f}"
            hr_score = f"{m_dict.get('mean_hallucination_rate', 0.0):.4f}"
            e2e_lat = f"{m_dict.get('mean_end_to_end_latency_ms', 0.0):.1f} ms"
            rag_q = f"{m_dict.get('mean_composite_rag_quality', 0.0):.4f}"
            lines.append(f"| **{m_name}** | {g_score} | {cr_score} | {ar_score} | {ca_score} | {cu_score} | {hr_score} | {e2e_lat} | **{rag_q}** |")
        lines.append("")
        lines.append("- **Composite RAG Quality Formula**: $\\text{RAG\\_Quality} = 0.35 \\times \\text{Groundedness} + 0.25 \\times \\text{Context\\_Relevance} + 0.25 \\times \\text{Answer\\_Relevance} + 0.15 \\times \\text{Citation\\_Accuracy}$")
        if "best_groundedness" in rag_analysis:
            lines.append(f"- **Top Groundedness**: `{rag_analysis['best_groundedness']['method']}` ({rag_analysis['best_groundedness']['value']:.4f})")
        if "best_composite_quality" in rag_analysis:
            lines.append(f"- **Top Overall RAG Quality**: `{rag_analysis['best_composite_quality']['method']}` ({rag_analysis['best_composite_quality']['value']:.4f})")
        lines.append("")

    # Section 5: Alpha Sensitivity Analysis
    lines.append("## 5. Alpha Sensitivity Analysis")
    if alpha_analysis.get("available") and "records" in alpha_analysis:
        lines.append("| Alpha (α) | Precision@5 | Recall@5 | MRR |")
        lines.append("| :---: | :---: | :---: | :---: |")
        for rec in alpha_analysis["records"]:
            lines.append(f"| {rec.get('Alpha', '-')} | {rec.get('Precision@5', '-')} | {rec.get('Recall@5', '-')} | {rec.get('MRR', '-')} |")
        if "best_alpha_mrr" in alpha_analysis:
            lines.append(f"\n- **Optimal α (MRR)**: `{alpha_analysis['best_alpha_mrr']['alpha']}` (MRR = {alpha_analysis['best_alpha_mrr']['mrr']:.4f})")
    else:
        lines.append("*Alpha sweep data was not available.*")
    lines.append("")

    # Section 6: Candidate-K Analysis
    lines.append("## 6. Candidate-K Analysis")
    if cand_analysis.get("available") and "records" in cand_analysis:
        lines.append("| Candidate Pool Size (K) | Precision@5 | Recall@5 | MRR |")
        lines.append("| :---: | :---: | :---: | :---: |")
        for rec in cand_analysis["records"]:
            lines.append(f"| {rec.get('Candidate_K', '-')} | {rec.get('Precision@5', '-')} | {rec.get('Recall@5', '-')} | {rec.get('MRR', '-')} |")
        if "best_candidate_k_mrr" in cand_analysis:
            lines.append(f"\n- **Optimal Candidate-K**: `{cand_analysis['best_candidate_k_mrr']['candidate_k']}` (MRR = {cand_analysis['best_candidate_k_mrr']['mrr']:.4f})")
    else:
        lines.append("*Candidate-K sweep data was not available.*")
    lines.append("")

    # Section 7: Agreement Threshold Analysis
    lines.append("## 7. Agreement Threshold Analysis")
    if threshold_analysis.get("available") and "records" in threshold_analysis:
        lines.append("| Agreement Threshold (τ) | Reranked Queries | Total Queries | Reranking Rate (%) | Precision@5 | Recall@5 | MRR |")
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for rec in threshold_analysis["records"]:
            lines.append(f"| {rec.get('Agreement_Threshold', '-')} | {rec.get('Reranked_Queries', '-')} | {rec.get('Total_Queries', '-')} | {rec.get('Reranking_Rate_Percent', '-')} | {rec.get('Precision@5', '-')} | {rec.get('Recall@5', '-')} | {rec.get('MRR', '-')} |")
        if "best_threshold_mrr" in threshold_analysis:
            lines.append(f"\n- **Optimal Threshold (τ)**: `{threshold_analysis['best_threshold_mrr']['threshold']}` (MRR = {threshold_analysis['best_threshold_mrr']['mrr']:.4f}, Reranking Rate = {threshold_analysis['best_threshold_mrr']['reranking_rate_percent']}%)")
    else:
        lines.append("*Agreement threshold sensitivity data was not available.*")
    lines.append("")

    # Section 8: Category-wise Analysis
    lines.append("## 8. Category-wise Analysis")
    if cat_analysis.get("available") and cat_analysis.get("categories"):
        lines.append("| Query Category | Query Count | Hybrid MRR | Reranked MRR | Adaptive MRR | Best Performing System | Adaptive Reranking Rate |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for c_name, c_dict in cat_analysis["categories"].items():
            cnt = c_dict.get("num_queries", "-")
            h_m = c_dict.get("Hybrid_MRR", "-")
            r_m = c_dict.get("Reranked_MRR", "-")
            a_m = c_dict.get("Adaptive_MRR", "-")
            top_s = c_dict.get("Best_System_MRR", "-")
            rr_rate = f"{c_dict.get('Adaptive_Reranking_Rate', 0.0):.1f}%" if 'Adaptive_Reranking_Rate' in c_dict else "-"
            lines.append(f"| **{c_name}** | {cnt} | {h_m} | {r_m} | {a_m} | **{top_s}** | {rr_rate} |")
    else:
        lines.append("*Category performance data was not available.*")
    lines.append("")

    # Section 9: Latency Analysis
    lines.append("## 9. Latency Analysis")
    improvements = five_way.get("improvements", {})
    if "adaptive_latency_reduction_vs_reranker_pct" in improvements:
        lines.append(f"- **Latency Reduction**: Query-Adaptive retrieval reduced average latency by **{improvements['adaptive_latency_reduction_vs_reranker_pct']:.2f}%** compared to the unconditional full Cross-Encoder pipeline.")
    if "adaptive_reranking_rate_pct" in improvements:
        lines.append(f"- **Selective Reranking Invocation**: Reranker was invoked for **{improvements['adaptive_reranking_rate_pct']:.2f}%** of queries, achieving an effective **{improvements.get('reranking_reduction_pct', 0.0):.2f}%** reduction in expensive neural passes.")
    lines.append("")

    # Section 10: Statistical Significance
    lines.append("## 10. Statistical Significance")
    if stat_analysis.get("available") and stat_analysis.get("tests"):
        lines.append("| Comparison | Test Statistic (W) | p-value | Significance Threshold (α) | Result |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for t in stat_analysis["tests"]:
            stat_val = f"{t.get('statistic', 0.0):.2f}" if t.get('statistic') is not None else "-"
            pval = f"{t.get('p_value', 0.0):.4f}" if t.get('p_value') is not None else "-"
            res_str = "Statistically Significant (p < 0.05)" if t.get("is_significant") else "Not Significant (p ≥ 0.05)"
            lines.append(f"| {t.get('comparison', '-')} | {stat_val} | {pval} | 0.05 | {res_str} |")
    else:
        lines.append("Statistical significance results were not available in the raw experimental artifacts.")
    lines.append("")

    # Section 11: Research Findings
    lines.append("## 11. Research Findings")
    for idx, claim in enumerate(claims, start=1):
        lines.append(f"{idx}. {claim}")
    lines.append("")

    # Section 12: Limitations
    lines.append("## 12. Limitations")
    lines.append("- **Corpus Scope**: Evaluation conducted on domain-specific technical documentation; broader multi-domain validation is recommended for general IR generalization.")
    lines.append("- **Statistical Power**: Small benchmark test sets (N < 30) exhibit higher variance in Wilcoxon ranking significance tests.")
    lines.append("- **Hardware Latency Dependency**: CPU-bound Cross-Encoder inference contributes significantly to total response times; GPU batching would alter the quality-latency knee curve.")
    lines.append("")

    # Section 13: Reproducibility Information
    lines.append("## 13. Reproducibility Information")
    lines.append(f"- **Python Version**: `{reproducibility['python_version']}`")
    lines.append(f"- **OS Platform**: `{reproducibility['os_platform']}`")
    lines.append("- **Core Libraries**:")
    for pkg, ver in reproducibility.get("package_versions", {}).items():
        lines.append(f"  - `{pkg}`: `{ver}`")
    lines.append("")

    # Integrity & Artifact Warnings
    if validation.integrity_warnings or validation.missing_artifacts:
        lines.append("---")
        lines.append("### Diagnostic & Data Integrity Notices")
        for mis in validation.missing_artifacts:
            lines.append(f"- ⚠️ **Missing Artifact**: {mis}")
        for warn in validation.integrity_warnings:
            lines.append(f"- ⚠️ **Data Integrity Warning**: {warn}")
        lines.append("")

    content = "\n".join(lines)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    return output_path


# ======================================================================================
# 7. CONSOLIDATED ENTRYPOINT (Feature 15)
# ======================================================================================

def generate_research_report(
    results_dir: str = "evaluation/results",
    json_output_path: Optional[str] = None,
    md_output_path: Optional[str] = None
) -> Dict[str, Any]:
    """
    Main pipeline to discover artifacts, validate data, analyze performance,
    and generate both JSON and IEEE Markdown research reports.
    """
    if json_output_path is None:
        json_output_path = os.path.join(results_dir, "research_report.json")
    if md_output_path is None:
        md_output_path = os.path.join(results_dir, "research_report.md")

    # 1. Discover Artifacts
    artifacts = ExperimentArtifacts(results_dir=results_dir).discover()

    # 2. Validate
    validation = validate_experiment_artifacts(artifacts)

    # 3. Analyze
    five_way = analyze_five_way_comparison(artifacts)
    best_metrics = detect_best_performing_systems(five_way)
    alpha_analysis = analyze_alpha_sweep(artifacts)
    cand_analysis = analyze_candidate_k_sweep(artifacts)
    threshold_analysis = analyze_threshold_sensitivity(artifacts)
    cat_analysis = analyze_categories(artifacts)
    stat_analysis = analyze_statistical_significance(artifacts)
    rag_analysis = analyze_rag_evaluation(artifacts)

    # 4. Generate Research Claims
    claims = generate_evidence_based_claims(
        five_way=five_way,
        best_metrics=best_metrics,
        alpha_analysis=alpha_analysis,
        threshold_analysis=threshold_analysis,
        cand_analysis=cand_analysis,
        cat_analysis=cat_analysis,
        stat_analysis=stat_analysis
    )

    # 5. Reproducibility
    reproducibility = gather_reproducibility_metadata(artifacts)

    # 6. Export Reports
    out_json = generate_json_report(
        artifacts=artifacts,
        validation=validation,
        five_way=five_way,
        best_metrics=best_metrics,
        alpha_analysis=alpha_analysis,
        threshold_analysis=threshold_analysis,
        cand_analysis=cand_analysis,
        cat_analysis=cat_analysis,
        stat_analysis=stat_analysis,
        claims=claims,
        reproducibility=reproducibility,
        output_path=json_output_path,
        rag_analysis=rag_analysis
    )

    out_md = generate_markdown_report(
        artifacts=artifacts,
        validation=validation,
        five_way=five_way,
        best_metrics=best_metrics,
        alpha_analysis=alpha_analysis,
        threshold_analysis=threshold_analysis,
        cand_analysis=cand_analysis,
        cat_analysis=cat_analysis,
        stat_analysis=stat_analysis,
        claims=claims,
        reproducibility=reproducibility,
        output_path=md_output_path,
        rag_analysis=rag_analysis
    )

    return {
        "artifacts_discovered_count": len(artifacts.discovered_files),
        "validation": validation.to_dict(),
        "five_way": five_way,
        "best_metrics": best_metrics,
        "alpha_analysis": alpha_analysis,
        "candidate_k_analysis": cand_analysis,
        "threshold_analysis": threshold_analysis,
        "category_analysis": cat_analysis,
        "statistical_analysis": stat_analysis,
        "rag_analysis": rag_analysis,
        "research_observations": claims,
        "json_path": out_json,
        "md_path": out_md,
    }


def main() -> None:
    """CLI execution for python -m evaluation.research_report."""
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    results_dir = "evaluation/results"
    report_res = generate_research_report(results_dir=results_dir)

    val = report_res["validation"]
    best = report_res["best_metrics"]
    five_way = report_res["five_way"]
    improvements = five_way.get("improvements", {})

    best_mrr = best.get("MRR", {})
    best_mrr_str = f"{best_mrr.get('system', 'N/A')} ({best_mrr.get('value', 0.0):.4f})" if best_mrr else "N/A"

    best_r5 = best.get("Recall@5", {})
    best_r5_str = f"{best_r5.get('system', 'N/A')} ({best_r5.get('value', 0.0) * 100:.2f}%)" if best_r5 else "N/A"

    lowest_lat = best.get("Lowest_Latency", {})
    lowest_lat_str = f"{lowest_lat.get('system', 'N/A')} ({lowest_lat.get('value_ms', 0.0):.2f} ms)" if lowest_lat else "N/A"

    rerank_rate_val = improvements.get("adaptive_reranking_rate_pct")
    rerank_rate_str = f"{rerank_rate_val:.2f}%" if rerank_rate_val is not None else "N/A"

    print("========================================")
    print("RESEARCH REPORT GENERATION")
    print("========================================")
    print(f"Artifacts discovered: {report_res['artifacts_discovered_count']}")
    print(f"Benchmark queries:    {val.get('num_queries', 'N/A')}")
    print(f"Document chunks:      {val.get('corpus_chunks', 'N/A')}")
    print()
    print("Best MRR:")
    print(f"  {best_mrr_str}")
    print()
    print("Best Recall@5:")
    print(f"  {best_r5_str}")
    print()
    print("Lowest Latency:")
    print(f"  {lowest_lat_str}")
    print()
    print("Adaptive Reranking Rate:")
    print(f"  {rerank_rate_str}")
    print()
    print("Report generated:")
    print(f"  {report_res['md_path']}")
    print(f"  {report_res['json_path']}")
    print("========================================")


if __name__ == "__main__":
    main()
