import re
import numpy as np
from rank_bm25 import BM25Okapi


def tokenize_text(text: str) -> list[str]:
    """
    Preprocess and tokenize text by lowercasing, removing special characters,
    and splitting into alphanumeric tokens.
    """
    if not text:
        return []
    # Replace non-alphanumeric characters with space and tokenize
    clean = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = [token for token in clean.split() if token.strip()]
    return tokens


def create_bm25_index(chunks: list[str]) -> BM25Okapi:
    """
    Build a BM25Okapi index over the list of text chunks.
    """
    tokenized_chunks = [tokenize_text(chunk) for chunk in chunks]
    return BM25Okapi(tokenized_chunks)


def get_bm25_scores(bm25: BM25Okapi, query: str) -> np.ndarray:
    """
    Calculate BM25 scores for all documents for a given query.
    """
    tokenized_query = tokenize_text(query)
    if not tokenized_query or bm25 is None:
        return np.zeros(bm25.corpus_size if bm25 is not None else 0, dtype=float)
    scores = np.array(bm25.get_scores(tokenized_query), dtype=float)
    return scores


def bm25_search(chunks: list[str], query: str, top_k: int = 5, bm25_index: BM25Okapi = None):
    """
    Perform BM25 keyword search.
    
    Parameters:
        chunks (list): List of text chunks
        query (str): User query
        top_k (int): Number of results to return
        bm25_index (BM25Okapi, optional): Pre-computed BM25 index
        
    Returns:
        top_indices (list): Best matching chunk indices
        top_scores (list): BM25 scores
    """
    if not chunks or not query.strip():
        return [], []

    if bm25_index is None:
        bm25_index = create_bm25_index(chunks)

    scores = get_bm25_scores(bm25_index, query)

    # Sort in descending order
    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )

    k = min(top_k, len(chunks))
    top_indices = [item[0] for item in ranked[:k]]
    top_scores = [float(item[1]) for item in ranked[:k]]

    return top_indices, top_scores