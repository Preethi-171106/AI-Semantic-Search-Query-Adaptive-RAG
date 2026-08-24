"""
Research-Grade RAG Evaluation Layer.
Provides deterministic, lightweight, reproducible evaluation metrics for Grounded RAG:
1. Answer Groundedness / Faithfulness
2. Context Relevance
3. Answer Relevance
4. Citation / Source Attribution Accuracy
5. Context Utilization
6. Hallucination Detection
7. Generation Success Rate
8. Granular Latency Metrics (Retrieval, Generation, End-to-End)
9. Transparent Composite RAG Quality Score
"""

import re
import math
from typing import List, Dict, Any, Optional, Tuple, Set


# Standard English Stopwords for lightweight NLP evaluation
STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

FALLBACK_OUT_OF_CONTEXT_PHRASE = "the retrieved pdf context does not contain enough information to answer this question"


def extract_content_tokens(text: str) -> List[str]:
    """Extract normalized alphanumeric content tokens excluding common stopwords."""
    if not text:
        return []
    words = re.findall(r"\b[a-zA-Z0-9_]+\b", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) >= 2]


def extract_sentences(text: str) -> List[str]:
    """Split text into substantive claim sentences/bullet points."""
    if not text:
        return []
    # Split by standard sentence terminators or markdown list bullets
    raw_lines = re.split(r"(?<=[.!?])\s+|\n+[\*\-\•\d\.\)]\s*|\n\n+", text.strip())
    sentences = []
    for line in raw_lines:
        cleaned = line.strip().strip("*-•# ")
        # Filter headers, source tags, trivial acknowledgments
        if len(cleaned) >= 12 and not cleaned.startswith("[Source"):
            sentences.append(cleaned)
    return sentences


# ---------------- 1. GROUNDEDNESS / FAITHFULNESS EVALUATION ----------------

def evaluate_groundedness(answer: str, retrieved_context: str) -> Dict[str, Any]:
    """
    Evaluate how much of the generated answer is faithful to and supported by the retrieved context.
    
    Returns:
    {
        "groundedness_score": float (in [0.0, 1.0]),
        "unsupported_claim_count": int,
        "unsupported_claims": List[str],
        "total_claims": int,
        "supported_claims": int
    }
    """
    if not answer or not answer.strip():
        return {
            "groundedness_score": 0.0,
            "unsupported_claim_count": 0,
            "unsupported_claims": [],
            "total_claims": 0,
            "supported_claims": 0
        }

    clean_ans_lower = answer.strip().lower()
    
    # Perfect grounding if model faithfully emitted the standardized out-of-context fallback
    if FALLBACK_OUT_OF_CONTEXT_PHRASE in clean_ans_lower:
        return {
            "groundedness_score": 1.0,
            "unsupported_claim_count": 0,
            "unsupported_claims": [],
            "total_claims": 1,
            "supported_claims": 1
        }

    if not retrieved_context or not retrieved_context.strip():
        claims = extract_sentences(answer)
        total = max(1, len(claims))
        return {
            "groundedness_score": 0.0,
            "unsupported_claim_count": total,
            "unsupported_claims": claims,
            "total_claims": total,
            "supported_claims": 0
        }

    claims = extract_sentences(answer)
    if not claims:
        # If text has no distinct sentences, evaluate token overlap directly
        ans_tokens = extract_content_tokens(answer)
        ctx_tokens = set(extract_content_tokens(retrieved_context))
        if not ans_tokens:
            return {"groundedness_score": 1.0, "unsupported_claim_count": 0, "unsupported_claims": [], "total_claims": 0, "supported_claims": 0}
        overlap = sum(1 for t in ans_tokens if t in ctx_tokens)
        score = round(min(1.0, max(0.0, overlap / len(ans_tokens))), 4)
        return {
            "groundedness_score": score,
            "unsupported_claim_count": 0 if score >= 0.6 else 1,
            "unsupported_claims": [] if score >= 0.6 else [answer],
            "total_claims": 1,
            "supported_claims": 1 if score >= 0.6 else 0
        }

    context_lower = retrieved_context.lower()
    context_tokens = set(extract_content_tokens(retrieved_context))
    
    supported_count = 0
    unsupported_claims = []

    for claim in claims:
        claim_tokens = extract_content_tokens(claim)
        if not claim_tokens:
            supported_count += 1
            continue

        # Check token containment ratio
        overlap_count = sum(1 for t in claim_tokens if t in context_tokens)
        token_ratio = overlap_count / len(claim_tokens)

        # Check sub-phrase or exact bigram matching in context
        claim_words = re.findall(r"\b[a-zA-Z0-9_]+\b", claim.lower())
        bigram_match = False
        if len(claim_words) >= 2:
            bigrams = [f"{claim_words[i]} {claim_words[i+1]}" for i in range(len(claim_words) - 1) if claim_words[i] not in STOPWORDS or claim_words[i+1] not in STOPWORDS]
            if bigrams:
                matched_bg = sum(1 for bg in bigrams if bg in context_lower)
                if matched_bg / len(bigrams) >= 0.4:
                    bigram_match = True

        # Claim is supported if substantive token coverage is >= 50% or strong bigram alignment
        if token_ratio >= 0.50 or bigram_match:
            supported_count += 1
        else:
            unsupported_claims.append(claim)

    total_claims = len(claims)
    groundedness_score = round(min(1.0, max(0.0, supported_count / total_claims)), 4) if total_claims > 0 else 1.0

    return {
        "groundedness_score": groundedness_score,
        "unsupported_claim_count": len(unsupported_claims),
        "unsupported_claims": unsupported_claims,
        "total_claims": total_claims,
        "supported_claims": supported_count
    }


# ---------------- 2. HALLUCINATION DETECTION ----------------

def detect_unsupported_claims(answer: str, retrieved_context: str) -> Tuple[List[str], float]:
    """
    Detect unsupported statements in generated answer and compute hallucination rate.
    Returns: (unsupported_claims_list, hallucination_rate ∈ [0.0, 1.0])
    """
    res = evaluate_groundedness(answer, retrieved_context)
    hallucination_rate = round(1.0 - res["groundedness_score"], 4)
    return res["unsupported_claims"], max(0.0, min(1.0, hallucination_rate))


# ---------------- 3. CONTEXT RELEVANCE EVALUATION ----------------

def evaluate_context_relevance(
    query: str,
    retrieved_context: str,
    query_concepts: Optional[List[str]] = None
) -> float:
    """
    Measure how relevant the retrieved context is to the user query.
    Calculates query term density and concept alignment within context.
    Returns: context_relevance_score ∈ [0.0, 1.0]
    """
    if not query or not query.strip() or not retrieved_context or not retrieved_context.strip():
        return 0.0

    query_tokens = extract_content_tokens(query)
    context_tokens = set(extract_content_tokens(retrieved_context))

    if not query_tokens:
        return 0.0

    # Query term coverage in context
    token_overlap = sum(1 for t in query_tokens if t in context_tokens)
    token_coverage = token_overlap / len(query_tokens)

    # Concept coverage if available
    concept_coverage = 0.0
    if query_concepts:
        ctx_lower = retrieved_context.lower()
        matched_concepts = sum(1 for c in query_concepts if c.lower() in ctx_lower)
        concept_coverage = matched_concepts / len(query_concepts)
        combined_score = (0.6 * token_coverage) + (0.4 * concept_coverage)
    else:
        combined_score = token_coverage

    return round(min(1.0, max(0.0, combined_score)), 4)


# ---------------- 4. ANSWER RELEVANCE EVALUATION ----------------

def evaluate_answer_relevance(
    query: str,
    answer: str,
    expected_answer: Optional[str] = None,
    required_concepts: Optional[List[str]] = None
) -> float:
    """
    Measure whether the generated answer directly addresses the query intent and required concepts.
    Returns: answer_relevance_score ∈ [0.0, 1.0]
    """
    if not query or not query.strip() or not answer or not answer.strip():
        return 0.0

    ans_lower = answer.lower()
    
    # If the answer is the out-of-context fallback, evaluate appropriate neutral relevance
    if FALLBACK_OUT_OF_CONTEXT_PHRASE in ans_lower:
        return 0.85

    query_tokens = extract_content_tokens(query)
    ans_tokens = set(extract_content_tokens(answer))

    if not query_tokens:
        return 0.0

    # 1. Query intent overlap with answer
    query_intent_coverage = sum(1 for t in query_tokens if t in ans_tokens) / len(query_tokens)

    # 2. Required concepts recall
    concept_score = 0.0
    if required_concepts:
        matched_c = sum(1 for c in required_concepts if c.lower() in ans_lower)
        concept_score = matched_c / len(required_concepts)

    # 3. Expected answer semantic overlap
    expected_overlap = 0.0
    if expected_answer:
        exp_tokens = set(extract_content_tokens(expected_answer))
        if exp_tokens:
            exp_overlap_count = sum(1 for t in exp_tokens if t in ans_tokens)
            expected_overlap = exp_overlap_count / len(exp_tokens)

    if required_concepts and expected_answer:
        relevance = (0.35 * query_intent_coverage) + (0.35 * concept_score) + (0.30 * expected_overlap)
    elif required_concepts:
        relevance = (0.50 * query_intent_coverage) + (0.50 * concept_score)
    elif expected_answer:
        relevance = (0.50 * query_intent_coverage) + (0.50 * expected_overlap)
    else:
        relevance = query_intent_coverage

    return round(min(1.0, max(0.0, relevance)), 4)


# ---------------- 5. CITATION ACCURACY EVALUATION ----------------

def evaluate_citation_accuracy(
    answer: str,
    sources: Optional[List[Dict[str, Any]]] = None
) -> float:
    """
    Verify that citations formatted like [Source i] or Source i map to valid, available retrieved sources.
    Returns: citation_accuracy ∈ [0.0, 1.0]
    """
    if not answer or not answer.strip():
        return 1.0

    # Extract all cited source numbers: [Source 1], [Source 2], Source 1, etc.
    citations = re.findall(r"(?:\[Source\s*(\d+)\]|Source\s*(\d+))", answer, re.IGNORECASE)
    cited_indices = []
    for c1, c2 in citations:
        num = c1 or c2
        if num:
            cited_indices.append(int(num))

    if not cited_indices:
        # If no citations used in answer, check if answer was fallback or standard text
        return 1.0

    if not sources:
        # Cited sources but no sources were available -> 0.0
        return 0.0

    valid_count = 0
    total_sources = len(sources)
    
    for idx in cited_indices:
        if 1 <= idx <= total_sources:
            valid_count += 1

    return round(min(1.0, max(0.0, valid_count / len(cited_indices))), 4)


# ---------------- 6. CONTEXT UTILIZATION ----------------

def compute_context_utilization(answer: str, retrieved_context: str) -> float:
    """
    Measure the proportion of retrieved context information utilized in synthesizing the answer.
    Returns: context_utilization ∈ [0.0, 1.0]
    """
    if not answer or not answer.strip() or not retrieved_context or not retrieved_context.strip():
        return 0.0

    if FALLBACK_OUT_OF_CONTEXT_PHRASE in answer.lower():
        return 0.0

    ctx_tokens = set(extract_content_tokens(retrieved_context))
    ans_tokens = extract_content_tokens(answer)

    if not ctx_tokens or not ans_tokens:
        return 0.0

    utilized_tokens = sum(1 for t in ans_tokens if t in ctx_tokens)
    # Scaled utilization based on answer density against context
    utilization_ratio = utilized_tokens / max(1, len(ans_tokens))
    
    return round(min(1.0, max(0.0, utilization_ratio)), 4)


# ---------------- 7. GENERATION SUCCESS RATE ----------------

def compute_generation_success_rate(records: List[Dict[str, Any]]) -> float:
    """Compute the fraction of successfully generated RAG answers."""
    if not records:
        return 0.0
    successful = sum(1 for r in records if r.get("generation_success", r.get("success", False)))
    return round(successful / len(records), 4)


# ---------------- 8. RAG LATENCY METRICS ----------------

def compute_rag_latency_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Calculate mean and standard deviation for retrieval, generation, and end-to-end latencies."""
    if not records:
        return {
            "mean_retrieval_latency_ms": 0.0,
            "mean_generation_latency_ms": 0.0,
            "mean_end_to_end_latency_ms": 0.0,
            "std_end_to_end_latency_ms": 0.0
        }

    ret_lats = [r.get("retrieval_latency_ms", 0.0) for r in records if r.get("retrieval_latency_ms") is not None]
    gen_lats = [r.get("generation_latency_ms", 0.0) for r in records if r.get("generation_latency_ms") is not None]
    e2e_lats = [r.get("end_to_end_latency_ms", 0.0) for r in records if r.get("end_to_end_latency_ms") is not None]

    mean_ret = sum(ret_lats) / len(ret_lats) if ret_lats else 0.0
    mean_gen = sum(gen_lats) / len(gen_lats) if gen_lats else 0.0
    mean_e2e = sum(e2e_lats) / len(e2e_lats) if e2e_lats else 0.0

    variance = sum((x - mean_e2e) ** 2 for x in e2e_lats) / len(e2e_lats) if len(e2e_lats) > 1 else 0.0
    std_e2e = math.sqrt(variance)

    return {
        "mean_retrieval_latency_ms": round(mean_ret, 2),
        "mean_generation_latency_ms": round(mean_gen, 2),
        "mean_end_to_end_latency_ms": round(mean_e2e, 2),
        "std_end_to_end_latency_ms": round(std_e2e, 2)
    }


# ---------------- 9. COMPOSITE RAG QUALITY SCORE ----------------

def compute_composite_rag_quality(
    groundedness: float,
    context_relevance: float,
    answer_relevance: float,
    citation_accuracy: float
) -> float:
    """
    Compute transparent composite RAG Quality Score (Secondary Benchmark Metric):
    Formula: 0.35 * Groundedness + 0.25 * Context_Relevance + 0.25 * Answer_Relevance + 0.15 * Citation_Accuracy
    """
    g = max(0.0, min(1.0, float(groundedness)))
    cr = max(0.0, min(1.0, float(context_relevance)))
    ar = max(0.0, min(1.0, float(answer_relevance)))
    ca = max(0.0, min(1.0, float(citation_accuracy)))

    composite = (0.35 * g) + (0.25 * cr) + (0.25 * ar) + (0.15 * ca)
    return round(composite, 4)


# ---------------- 10. FULL RECORD EVALUATION ----------------

def evaluate_rag_record(
    query: str,
    answer: str,
    retrieved_context: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    expected_answer: Optional[str] = None,
    required_concepts: Optional[List[str]] = None,
    retrieval_latency_ms: Optional[float] = 0.0,
    generation_latency_ms: Optional[float] = 0.0,
    generation_success: bool = True
) -> Dict[str, Any]:
    """
    Evaluate an end-to-end RAG generation record across all research metrics.
    """
    # 1. Groundedness and Unsupported claims
    g_res = evaluate_groundedness(answer, retrieved_context)
    groundedness = g_res["groundedness_score"]
    unsupported_count = g_res["unsupported_claim_count"]
    unsupported_claims = g_res["unsupported_claims"]
    hallucination_rate = round(1.0 - groundedness, 4)

    # 2. Context Relevance
    context_rel = evaluate_context_relevance(query, retrieved_context, required_concepts)

    # 3. Answer Relevance
    answer_rel = evaluate_answer_relevance(query, answer, expected_answer, required_concepts)

    # 4. Citation Accuracy
    citation_acc = evaluate_citation_accuracy(answer, sources)

    # 5. Context Utilization
    context_util = compute_context_utilization(answer, retrieved_context)

    # 6. Composite RAG Quality
    composite_quality = compute_composite_rag_quality(groundedness, context_rel, answer_rel, citation_acc)

    ret_lat = float(retrieval_latency_ms) if retrieval_latency_ms is not None else 0.0
    gen_lat = float(generation_latency_ms) if generation_latency_ms is not None else 0.0
    e2e_lat = ret_lat + gen_lat

    return {
        "groundedness_score": groundedness,
        "context_relevance_score": context_rel,
        "answer_relevance_score": answer_rel,
        "citation_accuracy": citation_acc,
        "context_utilization": context_util,
        "hallucination_rate": hallucination_rate,
        "unsupported_claim_count": unsupported_count,
        "unsupported_claims": unsupported_claims,
        "composite_rag_quality": composite_quality,
        "generation_success": bool(generation_success),
        "retrieval_latency_ms": round(ret_lat, 2),
        "generation_latency_ms": round(gen_lat, 2),
        "end_to_end_latency_ms": round(e2e_lat, 2)
    }
