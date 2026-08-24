import numpy as np
from rank_bm25 import BM25Okapi
import faiss
from sentence_transformers import SentenceTransformer

from modules.bm25_search import bm25_search
from modules.semantic_search import semantic_search
from modules.hybrid_search import hybrid_search


def precision_at_k(retrieved_indices: list[int], relevant_indices: list[int], k: int) -> float:
    """
    Calculate Precision@K:
    Proportion of retrieved items in the top-K that are relevant.
    
    Formula:
        Precision@K = |Retrieved@K ∩ Relevant| / K
    """
    if k <= 0 or not retrieved_indices:
        return 0.0
    top_k = retrieved_indices[:k]
    relevant_set = set(relevant_indices)
    relevant_retrieved = sum(1 for idx in top_k if idx in relevant_set)
    return float(relevant_retrieved / k)


def recall_at_k(retrieved_indices: list[int], relevant_indices: list[int], k: int) -> float:
    """
    Calculate Recall@K:
    Proportion of all relevant items that were retrieved in top-K.
    
    Formula:
        Recall@K = |Retrieved@K ∩ Relevant| / |Relevant|
    """
    if not relevant_indices:
        return 0.0
    if k <= 0 or not retrieved_indices:
        return 0.0
    top_k = retrieved_indices[:k]
    relevant_set = set(relevant_indices)
    relevant_retrieved = sum(1 for idx in top_k if idx in relevant_set)
    return float(relevant_retrieved / len(relevant_set))


def reciprocal_rank(retrieved_indices: list[int], relevant_indices: list[int]) -> float:
    """
    Calculate Reciprocal Rank (RR):
    1 / (rank of first relevant item, 1-indexed). If no relevant item is retrieved, returns 0.0.
    """
    if not relevant_indices or not retrieved_indices:
        return 0.0
    relevant_set = set(relevant_indices)
    for rank, idx in enumerate(retrieved_indices, start=1):
        if idx in relevant_set:
            return float(1.0 / rank)
    return 0.0


# Backward compatibility alias
def mean_reciprocal_rank(retrieved_indices: list[int], relevant_indices: list[int]) -> float:
    return reciprocal_rank(retrieved_indices, relevant_indices)


# Sample Evaluation Benchmark Dataset for quick fallback/tests
SAMPLE_EVALUATION_DATASET = [
    {
        "query_id": "Q01",
        "query": "What is Python list comprehension?",
        "category": "Exact Keyword",
        "relevant_chunks": [0, 1]
    },
    {
        "query_id": "Q02",
        "query": "How to handle exceptions using try except blocks?",
        "category": "Mixed",
        "relevant_chunks": [2, 3]
    },
    {
        "query_id": "Q03",
        "query": "Object oriented programming classes and objects inheritance",
        "category": "Semantic",
        "relevant_chunks": [4, 5]
    }
]


def evaluate_query_methods(
    chunks: list[str],
    query: str,
    relevant_chunks: list[int],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    max_k: int = 10,
    alpha: float = 0.6
) -> dict:
    """
    Retrieve rankings for a single query across BM25, FAISS, and Hybrid methods.
    
    Returns:
        dict: Dict containing retrieved chunk lists for 'bm25', 'faiss', and 'hybrid'.
    """
    k = min(max_k, len(chunks))
    
    # 1. BM25
    bm25_top, _ = bm25_search(chunks, query, top_k=k, bm25_index=bm25_index)
    
    # 2. Semantic (FAISS)
    sem_top, _, _ = semantic_search(model, faiss_index, chunks, query, top_k=k)
    
    # 3. Hybrid
    hybrid_res = hybrid_search(chunks, query, model, faiss_index, bm25_index, alpha=alpha, top_k=k)
    hybrid_top = [r["chunk_id"] for r in hybrid_res]
    
    return {
        "bm25": bm25_top,
        "faiss": sem_top,
        "hybrid": hybrid_top
    }


def evaluate_retrieval_system(
    chunks: list[str],
    dataset: list[dict],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    k_values: list[int] = [1, 3, 5, 10],
    alpha: float = 0.6
) -> dict:
    """
    Comprehensive evaluation across BM25, FAISS Semantic, and Hybrid retrieval.
    
    Calculates:
        - Precision@1, Precision@3, Precision@5, Precision@10
        - Recall@1, Recall@3, Recall@5, Recall@10
        - MRR
        
    Returns:
        dict: Complete metrics for BM25, FAISS, and Hybrid.
    """
    max_k = max(k_values) if k_values else 10
    methods = ["BM25", "FAISS", "Hybrid"]
    
    query_results = {
        m: {
            "mrr": [],
            **{f"precision@{k}": [] for k in k_values},
            **{f"recall@{k}": [] for k in k_values}
        }
        for m in methods
    }
    
    per_query_details = []

    for item in dataset:
        q = item["query"]
        rel = item.get("relevant_chunks", [])
        q_id = item.get("query_id", "")
        cat = item.get("category", "General")
        
        retrieved = evaluate_query_methods(
            chunks=chunks,
            query=q,
            relevant_chunks=rel,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            max_k=max_k,
            alpha=alpha
        )
        
        q_record = {
            "query_id": q_id,
            "query": q,
            "category": cat,
            "relevant_chunks": rel,
            "bm25_top": retrieved["bm25"],
            "faiss_top": retrieved["faiss"],
            "hybrid_top": retrieved["hybrid"]
        }
        per_query_details.append(q_record)
        
        method_map = {
            "BM25": retrieved["bm25"],
            "FAISS": retrieved["faiss"],
            "Hybrid": retrieved["hybrid"]
        }
        
        for m, ret_list in method_map.items():
            rr = reciprocal_rank(ret_list, rel)
            query_results[m]["mrr"].append(rr)
            for k in k_values:
                p = precision_at_k(ret_list, rel, k)
                r = recall_at_k(ret_list, rel, k)
                query_results[m][f"precision@{k}"].append(p)
                query_results[m][f"recall@{k}"].append(r)

    # Compute mean summary metrics
    summary = {}
    for m in methods:
        summary[m] = {
            "MRR": float(np.mean(query_results[m]["mrr"])) if query_results[m]["mrr"] else 0.0
        }
        for k in k_values:
            p_mean = float(np.mean(query_results[m][f"precision@{k}"])) if query_results[m][f"precision@{k}"] else 0.0
            r_mean = float(np.mean(query_results[m][f"recall@{k}"])) if query_results[m][f"recall@{k}"] else 0.0
            summary[m][f"Precision@{k}"] = p_mean
            summary[m][f"Recall@{k}"] = r_mean
            
    return {
        "summary": summary,
        "raw_query_results": query_results,
        "per_query_details": per_query_details,
        "num_queries": len(dataset),
        "k_values": k_values,
        "alpha": alpha
    }


def evaluate_categories(
    chunks: list[str],
    dataset: list[dict],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    k: int = 5,
    alpha: float = 0.6
) -> dict:
    """
    Calculate performance separately for each query category.
    """
    categories = sorted(list(set(item.get("category", "General") for item in dataset)))
    category_metrics = {}

    for cat in categories:
        cat_subset = [item for item in dataset if item.get("category", "General") == cat]
        if not cat_subset:
            continue
        eval_cat = evaluate_retrieval_system(
            chunks=chunks,
            dataset=cat_subset,
            model=model,
            faiss_index=faiss_index,
            bm25_index=bm25_index,
            k_values=[k],
            alpha=alpha
        )
        cat_summary = eval_cat["summary"]
        category_metrics[cat] = {
            "num_queries": len(cat_subset),
            "BM25_MRR": cat_summary["BM25"]["MRR"],
            f"BM25_P@{k}": cat_summary["BM25"][f"Precision@{k}"],
            f"BM25_R@{k}": cat_summary["BM25"][f"Recall@{k}"],
            "FAISS_MRR": cat_summary["FAISS"]["MRR"],
            f"FAISS_P@{k}": cat_summary["FAISS"][f"Precision@{k}"],
            f"FAISS_R@{k}": cat_summary["FAISS"][f"Recall@{k}"],
            "Hybrid_MRR": cat_summary["Hybrid"]["MRR"],
            f"Hybrid_P@{k}": cat_summary["Hybrid"][f"Precision@{k}"],
            f"Hybrid_R@{k}": cat_summary["Hybrid"][f"Recall@{k}"]
        }

    return category_metrics


def run_benchmark_evaluation(
    chunks: list[str],
    dataset: list[dict],
    model: SentenceTransformer,
    faiss_index: faiss.IndexFlatL2,
    bm25_index: BM25Okapi,
    k: int = 5,
    alpha: float = 0.6
) -> dict:
    """
    Run evaluation comparing BM25, Semantic (FAISS), and Hybrid search.
    Provides backward-compatible interface.
    """
    res = evaluate_retrieval_system(
        chunks=chunks,
        dataset=dataset,
        model=model,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        k_values=[k],
        alpha=alpha
    )
    # Map keys to matching format for backward compatibility
    summary = {
        "BM25 Keyword": {
            f"Precision@{k}": res["summary"]["BM25"][f"Precision@{k}"],
            f"Recall@{k}": res["summary"]["BM25"][f"Recall@{k}"],
            "MRR": res["summary"]["BM25"]["MRR"]
        },
        "Semantic (FAISS)": {
            f"Precision@{k}": res["summary"]["FAISS"][f"Precision@{k}"],
            f"Recall@{k}": res["summary"]["FAISS"][f"Recall@{k}"],
            "MRR": res["summary"]["FAISS"]["MRR"]
        },
        "Hybrid Search": {
            f"Precision@{k}": res["summary"]["Hybrid"][f"Precision@{k}"],
            f"Recall@{k}": res["summary"]["Hybrid"][f"Recall@{k}"],
            "MRR": res["summary"]["Hybrid"]["MRR"]
        }
    }
    return summary
