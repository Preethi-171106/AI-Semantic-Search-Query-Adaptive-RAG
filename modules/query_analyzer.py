import re
from typing import Optional, List, Dict, Any, Set, Tuple
import numpy as np


def compute_bm25_faiss_agreement(
    bm25_top_indices: List[int],
    faiss_top_indices: List[int],
    n: int = 10
) -> float:
    """
    Compute overlap agreement between the top-N BM25 and top-N FAISS retrieved chunk indices.
    
    Formula:
        Agreement@N = |BM25_top_N ∩ FAISS_top_N| / N
        
    Range: [0.0, 1.0]
    High agreement indicates that lexical and dense semantic models agree on the candidate pool.
    Low agreement indicates divergent retrieval signals where neural reranking can resolve conflict.
    """
    if n <= 0 or not bm25_top_indices or not faiss_top_indices:
        return 0.0
    
    top_bm25_set = set(bm25_top_indices[:n])
    top_faiss_set = set(faiss_top_indices[:n])
    
    intersection_size = len(top_bm25_set.intersection(top_faiss_set))
    return float(intersection_size / n)


def analyze_query_characteristics(
    query: str,
    bm25_top_scores: Optional[List[float]] = None,
    faiss_top_scores: Optional[List[float]] = None,
    agreement_score: float = 0.0
) -> Dict[str, Any]:
    """
    Extract transparent, interpretable linguistic and retrieval confidence features from a query.
    
    Features extracted:
        - token_count: Number of tokens in query
        - char_length: Query string length
        - is_question: Whether query begins with an interrogative / imperative keyword
        - technical_term_density: Presence of programming / syntax-specific terms
        - bm25_top_score: Highest lexical score from BM25
        - faiss_top_score: Highest semantic score from FAISS
        - agreement_score: Top-N agreement between BM25 and FAISS
        - inferred_query_type: Heuristic classification ('Exact Keyword', 'Semantic', 'Mixed', 'Challenging')
    """
    if not query or not query.strip():
        return {
            "query": "",
            "token_count": 0,
            "char_length": 0,
            "is_question": False,
            "technical_term_density": 0.0,
            "bm25_top_score": 0.0,
            "faiss_top_score": 0.0,
            "agreement_score": 0.0,
            "inferred_query_type": "Empty"
        }

    clean_q = query.strip()
    tokens = re.findall(r"\b\w+\b", clean_q.lower())
    token_count = len(tokens)
    unique_tokens = len(set(tokens))

    # Interrogative / imperative prefixes
    question_prefixes = {"what", "how", "why", "where", "when", "who", "which", "explain", "describe", "define"}
    is_question = bool(tokens and tokens[0] in question_prefixes)

    # Technical syntax & programming vocabulary in Python/IR
    technical_vocab = {
        "def", "class", "lambda", "json", "try", "except", "finally", "raise", "import", "sys",
        "for", "while", "break", "continue", "list", "dict", "tuple", "set", "comprehension",
        "generator", "iterator", "yield", "issubclass", "isinstance", "module", "package", "self",
        "open", "read", "write", "file", "dumps", "loads", "serialization", "inherit", "inheritance",
        "return", "function", "variable", "syntax", "argument", "parameter", "args", "kwargs"
    }

    technical_matches = [t for t in tokens if t in technical_vocab]
    tech_density = len(technical_matches) / token_count if token_count > 0 else 0.0

    bm25_max = float(np.max(bm25_top_scores)) if bm25_top_scores and len(bm25_top_scores) > 0 else 0.0
    faiss_max = float(np.max(faiss_top_scores)) if faiss_top_scores and len(faiss_top_scores) > 0 else 0.0

    # Heuristic Classification based on features (used for transparent reporting)
    if tech_density >= 0.35 and (bm25_max > 0.6 or agreement_score >= 0.5):
        inferred_type = "Exact Keyword"
    elif agreement_score <= 0.3 and tech_density >= 0.2:
        inferred_type = "Challenging"
    elif not is_question and tech_density >= 0.4:
        inferred_type = "Multi-term"
    elif tech_density >= 0.2 and is_question:
        inferred_type = "Mixed"
    else:
        inferred_type = "Semantic"

    return {
        "query": clean_q,
        "token_count": token_count,
        "unique_tokens": unique_tokens,
        "char_length": len(clean_q),
        "is_question": is_question,
        "technical_terms": technical_matches,
        "technical_term_density": round(tech_density, 3),
        "bm25_top_score": round(bm25_max, 4),
        "faiss_top_score": round(faiss_max, 4),
        "agreement_score": round(agreement_score, 4),
        "inferred_query_type": inferred_type
    }
