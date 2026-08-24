import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def create_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    """
    Create a FAISS L2 index from numpy embeddings array.
    """
    embeddings = np.array(embeddings).astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def get_semantic_all_scores(
    model: SentenceTransformer,
    index: faiss.IndexFlatL2,
    query: str,
    total_chunks: int
) -> np.ndarray:
    """
    Search FAISS index for all chunks to get distance metrics for hybrid fusion.
    Returns similarity scores (where higher is better).
    """
    if not query.strip() or total_chunks == 0 or index is None:
        return np.zeros(total_chunks, dtype=float)

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    k = min(total_chunks, index.ntotal)
    distances, indices = index.search(query_embedding, k=k)

    # Convert L2 distances to similarity scores: sim = 1 / (1 + distance)
    # Map back to original chunk index positions
    scores = np.zeros(total_chunks, dtype=float)
    for rank, idx in enumerate(indices[0]):
        if idx >= 0:
            dist = float(distances[0][rank])
            # Higher score for smaller distance
            scores[idx] = 1.0 / (1.0 + dist)

    return scores


def semantic_search(
    model: SentenceTransformer,
    index: faiss.IndexFlatL2,
    chunks: list[str],
    query: str,
    top_k: int = 5
):
    """
    Perform semantic vector search using FAISS.
    
    Returns:
        top_indices (list[int]): Indices of top matching chunks
        top_distances (list[float]): Raw L2 distances
        similarity_scores (list[float]): Percentage similarity scores [0-100]
    """
    if not chunks or not query.strip() or index is None:
        return [], [], []

    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype("float32")

    k = min(top_k, len(chunks), index.ntotal)
    distances, indices = index.search(query_embedding, k=k)

    top_indices = [int(idx) for idx in indices[0]]
    top_distances = [float(dist) for dist in distances[0]]
    
    # Calculate percentage similarity as in existing app.py: max(0, min(100, 100 - dist))
    # or normalized percentage
    similarity_percentages = [
        float(max(0.0, min(100.0, 100.0 - dist))) for dist in top_distances
    ]

    return top_indices, top_distances, similarity_percentages
