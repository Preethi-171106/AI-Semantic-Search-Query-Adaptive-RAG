"""
Multi-Chunk Grounded RAG Generation Layer.
Formats top-K retrieved chunks into structured context, generates strictly grounded prompts,
and handles Gemini API calls with robust error handling (HTTP 429, QuotaExceeded, missing keys).
"""

from typing import List, Dict, Any, Optional
import time


def build_structured_context(
    retrieved_chunks: List[Dict[str, Any]],
    pdf_name: str = "document.pdf",
    max_context_chars: Optional[int] = None
) -> str:
    """
    Build a clean, structured context from top-K retrieved chunks for Gemini RAG prompting.

    Example Format:
    [Source 1]
    Document: Tutorial_EDIT_compressed.pdf
    Chunk ID: 12
    Retrieval Rank: 1
    Content:
    <chunk text>

    [Source 2]
    ...
    """
    if not retrieved_chunks:
        return ""

    context_blocks = []
    total_chars = 0

    for i, res in enumerate(retrieved_chunks):
        rank = res.get("final_rank", i + 1)
        # Support both 0-indexed chunk_id and 1-indexed chunk display
        chunk_raw = res.get("chunk_id", res.get("chunk", i))
        chunk_id = chunk_raw + 1 if isinstance(chunk_raw, int) else str(chunk_raw)
        doc_name = res.get("document", res.get("pdf_name", pdf_name))
        text = res.get("text", "").strip()

        block = f"[Source {i + 1}]\nDocument: {doc_name}\nChunk ID: {chunk_id}\nRetrieval Rank: {rank}\nContent:\n{text}"
        
        if max_context_chars and (total_chars + len(block) > max_context_chars) and context_blocks:
            # Reached max context bound
            break

        context_blocks.append(block)
        total_chars += len(block)

    return "\n\n".join(context_blocks)


def build_grounded_rag_prompt(
    query: str,
    structured_context: str,
    search_method: str = "Query-Adaptive Hybrid"
) -> str:
    """
    Construct a strong grounded RAG prompt enforcing strict context constraints,
    cross-chunk synthesis, and standardized out-of-context response.
    """
    fallback_instruction = "The retrieved PDF context does not contain enough information to answer this question."

    prompt = f"""You are an expert AI research assistant specializing in grounded information retrieval.
Answer the user's question accurately, concisely, and strictly using ONLY the supplied PDF context below.

CRITICAL GROUNDING RULES:
1. Answer ONLY using the information explicitly provided in the supplied PDF context.
2. Do NOT use outside knowledge, prior assumptions, or unverified extrapolation.
3. If the answer is not present or cannot be directly inferred from the supplied context, explicitly reply with:
   "{fallback_instruction}"
4. Synthesize information across multiple retrieved sources when the answer is distributed across chunks.
5. Do NOT invent facts or hallucinate citations.
6. Keep the answer concise, structured, and clear, using bullet points where appropriate.
7. Prefer technically accurate terminology as found in the source text.
8. Cite relevant sources (e.g., [Source 1], [Source 2]) when referencing specific facts.

User Question:
{query}

Retrieved PDF Context (Ranked by {search_method}):
{structured_context}

Structured Grounded Answer:"""
    return prompt


def compute_rag_diagnostics(
    retrieved_chunks: List[Dict[str, Any]],
    search_method: str = "Query-Adaptive Hybrid",
    structured_context: str = ""
) -> Dict[str, Any]:
    """
    Calculate diagnostic metrics assessing the quality, density, and score distribution
    of the retrieved context sent to Gemini.
    """
    if not retrieved_chunks:
        return {
            "chunks_sent": 0,
            "total_chars": 0,
            "search_method": search_method,
            "best_chunk_score": 0.0,
            "avg_chunk_score": 0.0,
            "scores": []
        }

    scores = []
    for r in retrieved_chunks:
        if "hybrid_score" in r and r["hybrid_score"] is not None:
            scores.append(float(r["hybrid_score"]))
        elif "reranker_score" in r and r["reranker_score"] is not None:
            scores.append(float(r["reranker_score"]))
        elif "semantic_score" in r and r["semantic_score"] is not None:
            scores.append(float(r["semantic_score"]))
        elif "bm25_score" in r and r["bm25_score"] is not None:
            scores.append(float(r["bm25_score"]))
        elif "score" in r and r["score"] is not None:
            scores.append(float(r["score"]))

    best_score = float(scores[0]) if scores else 0.0
    avg_score = float(sum(scores) / len(scores)) if scores else 0.0
    total_chars = len(structured_context) if structured_context else sum(len(r.get("text", "")) for r in retrieved_chunks)

    return {
        "chunks_sent": len(retrieved_chunks),
        "total_chars": total_chars,
        "search_method": search_method,
        "best_chunk_score": round(best_score, 4),
        "avg_chunk_score": round(avg_score, 4),
        "scores": [round(s, 4) for s in scores]
    }


def generate_grounded_answer(
    model: Any,
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    pdf_name: str = "document.pdf",
    search_method: str = "Query-Adaptive Hybrid",
    top_k: int = 5,
    max_context_chars: Optional[int] = None
) -> Dict[str, Any]:
    """
    Execute end-to-end multi-chunk grounded RAG generation with robust error handling.
    
    Guarantees:
    - Never crashes on 429 Quota Exceeded or missing API key
    - Preserves retrieved source metadata
    - Returns structured diagnostic feedback
    """
    # 1. Slice to top_k chunks
    context_chunks = retrieved_chunks[:top_k] if retrieved_chunks else []

    # 2. Build structured context
    structured_context = build_structured_context(
        retrieved_chunks=context_chunks,
        pdf_name=pdf_name,
        max_context_chars=max_context_chars
    )

    # 3. Calculate Diagnostics
    diagnostics = compute_rag_diagnostics(
        retrieved_chunks=context_chunks,
        search_method=search_method,
        structured_context=structured_context
    )

    # 4. Handle empty retrieval case
    if not context_chunks or not structured_context.strip():
        return {
            "answer": "The retrieved PDF context does not contain enough information to answer this question.",
            "success": False,
            "error_type": "EmptyRetrieval",
            "error_message": "No relevant document chunks were retrieved for the provided query.",
            "prompt": "",
            "context": "",
            "context_chunks_count": 0,
            "total_context_chars": 0,
            "sources": [],
            "diagnostics": diagnostics
        }

    # 5. Build prompt
    prompt = build_grounded_rag_prompt(
        query=query,
        structured_context=structured_context,
        search_method=search_method
    )

    # 6. Format source attribution list
    sources = []
    for i, res in enumerate(context_chunks):
        chunk_raw = res.get("chunk_id", res.get("chunk", i))
        chunk_id = chunk_raw + 1 if isinstance(chunk_raw, int) else str(chunk_raw)
        
        # Primary score resolution
        score_val = None
        if res.get("reranker_score") is not None:
            score_val = res.get("reranker_score")
        elif res.get("hybrid_score") is not None:
            score_val = res.get("hybrid_score")
        elif res.get("semantic_score") is not None:
            score_val = res.get("semantic_score")
        elif res.get("bm25_score") is not None:
            score_val = res.get("bm25_score")
        elif res.get("score") is not None:
            score_val = res.get("score")

        sources.append({
            "rank": res.get("final_rank", i + 1),
            "document": res.get("document", res.get("pdf_name", pdf_name)),
            "chunk_id": chunk_id,
            "retrieval_method": search_method,
            "score": round(float(score_val), 4) if score_val is not None else None,
            "text_snippet": res.get("text", "")[:180] + ("..." if len(res.get("text", "")) > 180 else ""),
            "full_text": res.get("text", "")
        })

    # 7. Check if Gemini model is configured
    if model is None:
        return {
            "answer": "⚠️ Gemini API key is not configured (`GEMINI_API_KEY` missing). Multi-chunk retrieval succeeded and sources are displayed below.",
            "success": False,
            "error_type": "APIKeyMissing",
            "error_message": "GEMINI_API_KEY environment variable is not configured.",
            "prompt": prompt,
            "context": structured_context,
            "context_chunks_count": len(context_chunks),
            "total_context_chars": len(structured_context),
            "sources": sources,
            "diagnostics": diagnostics
        }

    # 8. Call Gemini with comprehensive exception handling
    try:
        response = model.generate_content(prompt)
        answer_text = response.text if hasattr(response, "text") and response.text else ""
        
        if not answer_text:
            return {
                "answer": "⚠️ Gemini returned an empty response. Retrieved context chunks are preserved below.",
                "success": False,
                "error_type": "EmptyResponse",
                "error_message": "Model returned an empty text response or was filtered by safety settings.",
                "prompt": prompt,
                "context": structured_context,
                "context_chunks_count": len(context_chunks),
                "total_context_chars": len(structured_context),
                "sources": sources,
                "diagnostics": diagnostics
            }

        return {
            "answer": answer_text,
            "success": True,
            "error_type": None,
            "error_message": None,
            "prompt": prompt,
            "context": structured_context,
            "context_chunks_count": len(context_chunks),
            "total_context_chars": len(structured_context),
            "sources": sources,
            "diagnostics": diagnostics
        }

    except Exception as e:
        err_str = str(e)
        is_429 = ("429" in err_str or "quota" in err_str.lower() or 
                  "rate" in err_str.lower() or "resourceexhausted" in err_str.lower())
        
        error_type = "QuotaExceeded (HTTP 429)" if is_429 else type(e).__name__
        
        if is_429:
            user_msg = (
                f"⚠️ **Gemini 2.5 Flash Rate Limit / Quota Exceeded (HTTP 429)**\n\n"
                f"Multi-chunk retrieval completed successfully with **{len(context_chunks)} relevant sources**, "
                f"but answer synthesis is temporarily paused due to API quota constraints. "
                f"The verified source chunks and diagnostics are preserved below."
            )
        else:
            user_msg = (
                f"⚠️ **Answer Generation Error ({error_type})**: {err_str}\n\n"
                f"Multi-chunk retrieval completed successfully with **{len(context_chunks)} relevant sources**. "
                f"The verified source chunks and diagnostics are preserved below."
            )

        return {
            "answer": user_msg,
            "success": False,
            "error_type": error_type,
            "error_message": err_str,
            "prompt": prompt,
            "context": structured_context,
            "context_chunks_count": len(context_chunks),
            "total_context_chars": len(structured_context),
            "sources": sources,
            "diagnostics": diagnostics
        }
