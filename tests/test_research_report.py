"""
Unit tests for evaluation/research_report.py module.
Uses isolated temporary directories to test all 10 validation and reporting features.
"""

import os
import sys
import json
import unittest
import tempfile
import pandas as pd

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from evaluation.research_report import (
    ExperimentArtifacts,
    validate_experiment_artifacts,
    analyze_five_way_comparison,
    detect_best_performing_systems,
    analyze_alpha_sweep,
    analyze_candidate_k_sweep,
    analyze_threshold_sensitivity,
    analyze_categories,
    analyze_statistical_significance,
    generate_research_report,
    generate_evidence_based_claims,
)


class TestResearchReport(unittest.TestCase):

    def setUp(self):
        # Create a temporary directory for test artifacts
        self.test_dir = tempfile.TemporaryDirectory()
        self.results_path = self.test_dir.name

    def tearDown(self):
        self.test_dir.cleanup()

    def _create_dummy_experiment_data(self):
        """Helper to create synthetic experiment artifacts."""
        # 1. summary.json
        summary_data = {
            "num_queries": 10,
            "corpus_chunks": 100,
            "document": "test_doc.pdf",
            "k": 5,
            "best_alpha": 0.5,
            "best_candidate_k": 20,
            "best_agreement_threshold": 0.5,
            "reranking_rate_percent": 60.0,
            "latency_summary_ms": {
                "hybrid_avg_latency_ms": 15.0,
                "reranker_avg_latency_ms": 500.0,
                "adaptive_avg_latency_ms": 250.0
            }
        }
        with open(os.path.join(self.results_path, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary_data, f)

        # 2. method_comparison.csv
        method_df = pd.DataFrame([
            {"Method": "BM25 Keyword", "MRR": 0.40, "Precision@5": 0.15, "Recall@5": 0.45},
            {"Method": "FAISS Semantic", "MRR": 0.45, "Precision@5": 0.18, "Recall@5": 0.50},
            {"Method": "Hybrid Search (α=0.5)", "MRR": 0.55, "Precision@5": 0.22, "Recall@5": 0.65},
            {"Method": "Hybrid + Cross-Encoder Reranker", "MRR": 0.58, "Precision@5": 0.25, "Recall@5": 0.70},
            {"Method": "Query-Adaptive Hybrid Search", "MRR": 0.62, "Precision@5": 0.26, "Recall@5": 0.72}
        ])
        method_df.to_csv(os.path.join(self.results_path, "method_comparison.csv"), index=False)

        # 3. alpha_experiment.csv
        alpha_df = pd.DataFrame([
            {"Alpha": 0.0, "Precision@5": 0.15, "Recall@5": 0.45, "MRR": 0.40},
            {"Alpha": 0.5, "Precision@5": 0.22, "Recall@5": 0.65, "MRR": 0.55},
            {"Alpha": 1.0, "Precision@5": 0.18, "Recall@5": 0.50, "MRR": 0.45}
        ])
        alpha_df.to_csv(os.path.join(self.results_path, "alpha_experiment.csv"), index=False)

        # 4. candidate_k_experiment.csv
        cand_df = pd.DataFrame([
            {"Candidate_K": 10, "Precision@5": 0.20, "Recall@5": 0.60, "MRR": 0.50},
            {"Candidate_K": 20, "Precision@5": 0.25, "Recall@5": 0.70, "MRR": 0.58},
            {"Candidate_K": 30, "Precision@5": 0.25, "Recall@5": 0.70, "MRR": 0.58}
        ])
        cand_df.to_csv(os.path.join(self.results_path, "candidate_k_experiment.csv"), index=False)

        # 5. adaptive_threshold_experiment.csv
        thresh_df = pd.DataFrame([
            {"Agreement_Threshold": 0.3, "Reranked_Queries": 3, "Total_Queries": 10, "Reranking_Rate_Percent": 30.0, "Precision@5": 0.23, "Recall@5": 0.68, "MRR": 0.59},
            {"Agreement_Threshold": 0.5, "Reranked_Queries": 6, "Total_Queries": 10, "Reranking_Rate_Percent": 60.0, "Precision@5": 0.26, "Recall@5": 0.72, "MRR": 0.62},
            {"Agreement_Threshold": 0.8, "Reranked_Queries": 9, "Total_Queries": 10, "Reranking_Rate_Percent": 90.0, "Precision@5": 0.25, "Recall@5": 0.70, "MRR": 0.58}
        ])
        thresh_df.to_csv(os.path.join(self.results_path, "adaptive_threshold_experiment.csv"), index=False)

        # 6. category_results.csv
        cat_df = pd.DataFrame([
            {"Category": "Exact Keyword", "num_queries": 5, "Hybrid_MRR": 0.70, "Reranked_MRR": 0.68, "Adaptive_MRR": 0.70, "Adaptive_Reranking_Rate": 40.0},
            {"Category": "Semantic", "num_queries": 5, "Hybrid_MRR": 0.40, "Reranked_MRR": 0.52, "Adaptive_MRR": 0.54, "Adaptive_Reranking_Rate": 80.0}
        ])
        cat_df.to_csv(os.path.join(self.results_path, "category_results.csv"), index=False)

        # 7. adaptive_statistics.json
        stats_data = {
            "statistical_tests": {
                "adaptive_vs_hybrid": {
                    "statistic": 5.0,
                    "p_value": 0.042,
                    "is_significant": True
                },
                "adaptive_vs_reranker": {
                    "statistic": 8.0,
                    "p_value": 0.35,
                    "is_significant": False
                }
            }
        }
        with open(os.path.join(self.results_path, "adaptive_statistics.json"), "w", encoding="utf-8") as f:
            json.dump(stats_data, f)

    def test_artifact_discovery(self):
        """Test 1: Result discovery identifies all CSV and JSON files based on content."""
        self._create_dummy_experiment_data()
        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()

        self.assertGreater(len(artifacts.discovered_files), 0)
        self.assertIsNotNone(artifacts.summary_json)
        self.assertIsNotNone(artifacts.method_comparison_df)
        self.assertIsNotNone(artifacts.alpha_df)
        self.assertIsNotNone(artifacts.candidate_k_df)
        self.assertIsNotNone(artifacts.threshold_df)
        self.assertIsNotNone(artifacts.category_df)
        self.assertIsNotNone(artifacts.statistics_json)

    def test_missing_artifact_handling(self):
        """Test 2: Validation gracefully detects and reports missing artifacts."""
        # Empty directory
        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()
        val = validate_experiment_artifacts(artifacts)

        self.assertFalse(val.is_valid)
        self.assertGreater(len(val.missing_artifacts), 0)

    def test_metric_validation_and_integrity_warnings(self):
        """Test 3: Checks out-of-range metrics and NaN handling."""
        # Create dirty table with NaN and out of bound metric
        dirty_df = pd.DataFrame([
            {"Method": "Test Method", "MRR": 1.5, "Precision@5": None, "Recall@5": -0.2}
        ])
        dirty_df.to_csv(os.path.join(self.results_path, "method_comparison.csv"), index=False)

        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()
        val = validate_experiment_artifacts(artifacts)

        self.assertGreater(len(val.integrity_warnings), 0)

    def test_best_metric_detection(self):
        """Test 4: Automatically identifies top-performing system for MRR, Recall, and Latency."""
        self._create_dummy_experiment_data()
        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()
        five_way = analyze_five_way_comparison(artifacts)
        best = detect_best_performing_systems(five_way)

        self.assertIn("MRR", best)
        self.assertEqual(best["MRR"]["system"], "Query-Adaptive Hybrid Search")
        self.assertEqual(best["MRR"]["value"], 0.62)

        self.assertIn("Recall@5", best)
        self.assertEqual(best["Recall@5"]["system"], "Query-Adaptive Hybrid Search")

        self.assertIn("Lowest_Latency", best)
        self.assertIn("Hybrid", best["Lowest_Latency"]["system"])

    def test_alpha_optimization_detection(self):
        """Test 5: Correctly detects optimal alpha from sweep."""
        self._create_dummy_experiment_data()
        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()
        alpha_res = analyze_alpha_sweep(artifacts)

        self.assertTrue(alpha_res["available"])
        self.assertEqual(alpha_res["best_alpha_mrr"]["alpha"], 0.5)
        self.assertEqual(alpha_res["best_alpha_mrr"]["mrr"], 0.55)

    def test_threshold_optimization_detection(self):
        """Test 6: Correctly detects optimal agreement threshold."""
        self._create_dummy_experiment_data()
        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()
        thresh_res = analyze_threshold_sensitivity(artifacts)

        self.assertTrue(thresh_res["available"])
        self.assertEqual(thresh_res["best_threshold_mrr"]["threshold"], 0.5)
        self.assertEqual(thresh_res["best_threshold_mrr"]["mrr"], 0.62)
        self.assertEqual(thresh_res["best_threshold_mrr"]["reranking_rate_percent"], 60.0)

    def test_candidate_k_detection(self):
        """Test 7: Detects best Candidate-K pool size."""
        self._create_dummy_experiment_data()
        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()
        cand_res = analyze_candidate_k_sweep(artifacts)

        self.assertTrue(cand_res["available"])
        self.assertEqual(cand_res["best_candidate_k_mrr"]["candidate_k"], 20)
        self.assertEqual(cand_res["best_candidate_k_mrr"]["mrr"], 0.58)

    def test_statistical_result_parsing(self):
        """Test 8: Evaluates Wilcoxon significance correctly based on alpha=0.05."""
        self._create_dummy_experiment_data()
        artifacts = ExperimentArtifacts(results_dir=self.results_path).discover()
        stats_res = analyze_statistical_significance(artifacts)

        self.assertTrue(stats_res["available"])
        self.assertEqual(len(stats_res["tests"]), 2)

        # adaptive_vs_hybrid had p=0.042 -> significant
        sig_test = next((t for t in stats_res["tests"] if "hybrid" in t["comparison"].lower()), None)
        self.assertIsNotNone(sig_test)
        self.assertTrue(sig_test["is_significant"])

        # adaptive_vs_reranker had p=0.35 -> not significant
        insig_test = next((t for t in stats_res["tests"] if "reranker" in t["comparison"].lower()), None)
        self.assertIsNotNone(insig_test)
        self.assertFalse(insig_test["is_significant"])

    def test_json_and_markdown_generation(self):
        """Test 9 & 10: Generates research_report.json and research_report.md."""
        self._create_dummy_experiment_data()
        report = generate_research_report(results_dir=self.results_path)

        json_file = report["json_path"]
        md_file = report["md_path"]

        self.assertTrue(os.path.exists(json_file))
        self.assertTrue(os.path.exists(md_file))

        # Verify JSON content
        with open(json_file, "r", encoding="utf-8") as f:
            j_data = json.load(f)
        self.assertIn("dataset", j_data)
        self.assertIn("systems", j_data)
        self.assertIn("best_metrics", j_data)
        self.assertIn("research_observations", j_data)

        # Verify Markdown content
        with open(md_file, "r", encoding="utf-8") as f:
            md_text = f.read()
        self.assertIn("# Experimental Evaluation Report", md_text)
        self.assertIn("## 1. Dataset", md_text)
        self.assertIn("## 4. Overall Results", md_text)
        self.assertIn("## 10. Statistical Significance", md_text)
        self.assertIn("## 13. Reproducibility Information", md_text)


if __name__ == "__main__":
    unittest.main()
