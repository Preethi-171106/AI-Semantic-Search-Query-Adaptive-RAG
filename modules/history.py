import pandas as pd
from datetime import datetime
import os
from typing import Optional, Union


def save_search_history(
    query: str,
    answer: str,
    pdf_name: str,
    chunk: Union[int, str],
    similarity: float,
    search_mode: str = "Hybrid",
    bm25_score: float = 0.0,
    semantic_score: float = 0.0,
    hybrid_score: float = 0.0,
    alpha: float = 0.4,
    top_k: int = 5,
    candidate_k: Optional[int] = None,
    reranker_score: Optional[float] = None,
    initial_rank: Optional[int] = None,
    final_rank: Optional[int] = None,
    query_type: Optional[str] = None,
    agreement: Optional[float] = None,
    reranking_used: Optional[bool] = None,
    reranking_reason: Optional[str] = None,
    latency_ms: Optional[float] = None,
    context_chunks: Optional[int] = None,
    generation_succeeded: Optional[bool] = True,
    gemini_error: Optional[str] = None,
    history_file: str = "search_history.csv"
):
    """
    Save user search history, retrieved chunk information, scores, parameters, and AI answer.
    Supports baseline search modes, Cross-Encoder reranked queries, Query-Adaptive routing,
    and multi-chunk grounded RAG diagnostics.
    """
    history = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Question": query,
        "Answer": answer,
        "PDF": pdf_name,
        "Chunk": chunk,
        "Search Mode": search_mode,
        "Alpha": round(float(alpha), 2) if alpha is not None else None,
        "Candidate-K": int(candidate_k) if candidate_k is not None else int(top_k),
        "Top-K": int(top_k),
        "Similarity": round(float(similarity), 2),
        "BM25 Score": round(float(bm25_score), 4),
        "Semantic Score": round(float(semantic_score), 4),
        "Hybrid Score": round(float(hybrid_score), 4),
        "Reranker Score": round(float(reranker_score), 4) if reranker_score is not None else None,
        "Initial Rank": int(initial_rank) if initial_rank is not None else 1,
        "Final Rank": int(final_rank) if final_rank is not None else 1,
        "Query Type": query_type,
        "Agreement": round(float(agreement), 4) if agreement is not None else None,
        "Reranking Used": reranking_used,
        "Reranking Reason": reranking_reason,
        "Latency (ms)": round(float(latency_ms), 2) if latency_ms is not None else None,
        "Context Chunks": int(context_chunks) if context_chunks is not None else int(top_k),
        "Generation Succeeded": generation_succeeded if generation_succeeded is not None else True,
        "Gemini Error": gemini_error if gemini_error is not None else None
    }

    history_df = pd.DataFrame([history])

    if os.path.exists(history_file):
        try:
            existing_df = pd.read_csv(history_file)
            combined_df = pd.concat([existing_df, history_df], ignore_index=True)
            combined_df.to_csv(history_file, index=False)
        except Exception:
            history_df.to_csv(
                history_file,
                mode="a",
                header=False,
                index=False
            )
    else:
        history_df.to_csv(
            history_file,
            index=False
        )


def load_search_history(history_file: str = "search_history.csv") -> pd.DataFrame:
    """
    Load search history records as a DataFrame.
    """
    if os.path.exists(history_file):
        try:
            return pd.read_csv(history_file)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()