# Experimental Evaluation Report

> **Project**: AI Semantic Search Engine — Multi-Stage Retrieval & Adaptive Fusion
> **Report Generation Date**: 2026-08-24 19:19:45

---

## 1. Dataset
- **Target Corpus**: `Tutorial_EDIT_compressed.pdf`
- **Total Document Chunks**: 748
- **Benchmark Ground-Truth Queries**: 18
- **Chunking Parameters**: Size = 500 chars, Overlap = 100 chars

## 2. Experimental Configuration
- **Dense Vector Embeddings**: `all-MiniLM-L6-v2 (384-dimensional dense vectors)` (FAISS IndexFlatL2 with Cosine/L2 distance)
- **Lexical BM25**: `BM25Okapi` ($k_1=1.5, b=0.75$) with term-frequency lowercasing
- **Neural Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Alpha Weight Sweep Range**: `[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]`
- **Candidate Pool Size Range**: `[5, 10, 20, 30, 40, 50]`
- **Agreement Threshold Range**: `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`

## 3. Retrieval Systems
The evaluation benchmark systematically compares five retrieval paradigms:
1. **BM25 Keyword Search**: Exact lexical matching baseline using Okapi BM25.
2. **FAISS Dense Semantic Search**: Dense embedding retrieval via Sentence-Transformers and FAISS.
3. **Hybrid Search (Convex Fusion)**: Linear combination $S_{\text{hybrid}} = \alpha \cdot S_{\text{dense}} + (1 - \alpha) \cdot S_{\text{bm25}}$ after Min-Max score normalization.
4. **Full Cross-Encoder Reranking**: Full two-stage pipeline where the top candidate pool is reranked with a Cross-Encoder for every query.
5. **Query-Adaptive Hybrid Search**: Dynamic routing that executes neural reranking only when BM25-FAISS retrieval agreement falls below threshold $\tau$.

## 4. Overall Results
| Retrieval System | MRR | Precision@1 | Recall@1 | Precision@3 | Recall@3 | Precision@5 | Recall@5 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 Keyword** | 0.5126 | 0.3889 | 0.2037 | 0.2593 | 0.4259 | 0.1778 | 0.5093 | - |
| **FAISS Semantic** | 0.5181 | 0.3889 | 0.1852 | 0.2778 | 0.3981 | 0.2000 | 0.4722 | - |
| **Hybrid Search (α=0.4)** | 0.6191 | 0.5000 | 0.2593 | 0.3333 | 0.5463 | 0.2444 | 0.6852 | 12.51 ms |
| **Hybrid + Cross-Encoder Reranker (Cand_K=30)** | 0.5617 | 0.3889 | 0.1852 | 0.3519 | 0.5370 | 0.2778 | 0.7315 | 866.99 ms |
| **Query-Adaptive Hybrid Search (Thresh=0.6)** | 0.6219 | 0.5000 | 0.2315 | 0.3704 | 0.5648 | 0.2667 | 0.7037 | 649.00 ms |

## 4.1 Grounded RAG Generation & Answer Quality Evaluation
The Grounded RAG generation layer evaluates multi-chunk context synthesis across all five retrieval pipelines:

| Retrieval + RAG Pipeline | Groundedness | Context Relevance | Answer Relevance | Citation Accuracy | Context Utilization | Hallucination Rate | Mean E2E Latency | Composite RAG Quality |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 + RAG** | 0.9704 | 0.8674 | 0.4266 | 1.0000 | 0.8376 | 0.0296 | 2039.9 ms | **0.8131** |
| **FAISS + RAG** | 0.9722 | 0.7378 | 0.3271 | 1.0000 | 0.8447 | 0.0278 | 289.6 ms | **0.7565** |
| **Hybrid + RAG** | 0.9519 | 0.8703 | 0.3116 | 1.0000 | 0.8463 | 0.0481 | 538.3 ms | **0.7786** |
| **Full Cross-Encoder + RAG** | 0.9683 | 0.8272 | 0.4542 | 1.0000 | 0.8325 | 0.0317 | 4242.8 ms | **0.8092** |
| **Query-Adaptive Hybrid + RAG** | 0.9889 | 0.8309 | 0.3280 | 1.0000 | 0.8578 | 0.0111 | 1021.0 ms | **0.7858** |

- **Composite RAG Quality Formula**: $\text{RAG\_Quality} = 0.35 \times \text{Groundedness} + 0.25 \times \text{Context\_Relevance} + 0.25 \times \text{Answer\_Relevance} + 0.15 \times \text{Citation\_Accuracy}$
- **Top Groundedness**: `Query-Adaptive Hybrid + RAG` (0.9889)
- **Top Overall RAG Quality**: `BM25 + RAG` (0.8131)

## 5. Alpha Sensitivity Analysis
| Alpha (α) | Precision@5 | Recall@5 | MRR |
| :---: | :---: | :---: | :---: |
| 0.0 | 0.1778 | 0.5093 | 0.4954 |
| 0.1 | 0.2 | 0.5926 | 0.5407 |
| 0.2 | 0.2 | 0.5926 | 0.5407 |
| 0.3 | 0.2222 | 0.6296 | 0.613 |
| 0.4 | 0.2444 | 0.6852 | 0.613 |
| 0.5 | 0.2333 | 0.6296 | 0.5833 |
| 0.6 | 0.2333 | 0.6296 | 0.6019 |
| 0.7 | 0.2222 | 0.6111 | 0.588 |
| 0.8 | 0.2222 | 0.6111 | 0.5231 |
| 0.9 | 0.2222 | 0.5833 | 0.5204 |
| 1.0 | 0.2 | 0.4722 | 0.4926 |

- **Optimal α (MRR)**: `0.3` (MRR = 0.6130)

## 6. Candidate-K Analysis
| Candidate Pool Size (K) | Precision@5 | Recall@5 | MRR |
| :---: | :---: | :---: | :---: |
| 5 | 0.2444 | 0.6852 | 0.5 |
| 10 | 0.2444 | 0.6574 | 0.4815 |
| 20 | 0.2667 | 0.713 | 0.5556 |
| 30 | 0.2778 | 0.7315 | 0.5556 |
| 40 | 0.2778 | 0.7315 | 0.5556 |
| 50 | 0.2778 | 0.7315 | 0.5556 |

- **Optimal Candidate-K**: `20` (MRR = 0.5556)

## 7. Agreement Threshold Analysis
| Agreement Threshold (τ) | Reranked Queries | Total Queries | Reranking Rate (%) | Precision@5 | Recall@5 | MRR |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.1 | 1 | 18 | 5.56 | 0.2444 | 0.6852 | 0.613 |
| 0.2 | 1 | 18 | 5.56 | 0.2444 | 0.6852 | 0.613 |
| 0.3 | 5 | 18 | 27.78 | 0.2667 | 0.7315 | 0.6037 |
| 0.4 | 7 | 18 | 38.89 | 0.2667 | 0.7315 | 0.5852 |
| 0.5 | 10 | 18 | 55.56 | 0.2667 | 0.7315 | 0.5713 |
| 0.6 | 13 | 18 | 72.22 | 0.2667 | 0.7037 | 0.6157 |
| 0.7 | 17 | 18 | 94.44 | 0.2778 | 0.7315 | 0.5556 |
| 0.8 | 18 | 18 | 100.0 | 0.2778 | 0.7315 | 0.5556 |
| 0.9 | 18 | 18 | 100.0 | 0.2778 | 0.7315 | 0.5556 |

- **Optimal Threshold (τ)**: `0.6` (MRR = 0.6157, Reranking Rate = 72.22%)

## 8. Category-wise Analysis
| Query Category | Query Count | Hybrid MRR | Reranked MRR | Adaptive MRR | Best Performing System | Adaptive Reranking Rate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Challenging** | 3.0 | 0.4444 | 0.8333 | 0.8333 | **Full Reranker** | 100.0% |
| **Exact Keyword** | 4.0 | 0.875 | 0.8125 | 0.8125 | **Hybrid Search** | 75.0% |
| **Mixed** | 4.0 | 0.875 | 0.5625 | 0.75 | **Hybrid Search** | 50.0% |
| **Multi-term** | 3.0 | 0.4 | 0.2222 | 0.3333 | **Hybrid Search** | 33.3% |
| **Semantic** | 4.0 | 0.375 | 0.3333 | 0.3333 | **Hybrid Search** | 100.0% |

## 9. Latency Analysis
- **Latency Reduction**: Query-Adaptive retrieval reduced average latency by **25.14%** compared to the unconditional full Cross-Encoder pipeline.
- **Selective Reranking Invocation**: Reranker was invoked for **72.22%** of queries, achieving an effective **27.78%** reduction in expensive neural passes.

## 10. Statistical Significance
| Comparison | Test Statistic (W) | p-value | Significance Threshold (α) | Result |
| :--- | :---: | :---: | :---: | :---: |
| Adaptive Vs Hybrid | 8.50 | 0.6741 | 0.05 | Not Significant (p ≥ 0.05) |
| Adaptive Vs Reranker | 2.00 | 0.2733 | 0.05 | Not Significant (p ≥ 0.05) |

## 11. Research Findings
1. The highest overall Mean Reciprocal Rank was achieved by Query-Adaptive Hybrid Search (Thresh=0.6) with an MRR of 0.6219.
2. The highest Recall@5 was obtained by Hybrid + Cross-Encoder Reranker (Cand_K=30) (73.15%).
3. Convex hybrid fusion optimization identified α=0.3 as the peak weighting parameter, yielding an MRR of 0.6130.
4. Query-Adaptive routing reduced end-to-end latency by 25.14% relative to full Cross-Encoder execution by selectively invoking neural reranking for only 72.22% of queries.
5. Candidate pool depth analysis established K=20 as the optimal pre-filtering boundary for neural reranking.
6. For 'Challenging' queries, Full Reranker delivered the strongest retrieval performance (MRR: 0.8333).
7. For 'Exact Keyword' queries, Hybrid Search delivered the strongest retrieval performance (MRR: 0.8750).
8. For 'Mixed' queries, Hybrid Search delivered the strongest retrieval performance (MRR: 0.8750).
9. For 'Multi-term' queries, Hybrid Search delivered the strongest retrieval performance (MRR: 0.4000).
10. For 'Semantic' queries, Hybrid Search delivered the strongest retrieval performance (MRR: 0.3750).
11. Paired Wilcoxon signed-rank tests indicated that score differences did not reach formal statistical significance at the α=0.05 threshold across the benchmark corpus.

## 12. Limitations
- **Corpus Scope**: Evaluation conducted on domain-specific technical documentation; broader multi-domain validation is recommended for general IR generalization.
- **Statistical Power**: Small benchmark test sets (N < 30) exhibit higher variance in Wilcoxon ranking significance tests.
- **Hardware Latency Dependency**: CPU-bound Cross-Encoder inference contributes significantly to total response times; GPU batching would alter the quality-latency knee curve.

## 13. Reproducibility Information
- **Python Version**: `3.14.6`
- **OS Platform**: `Windows-11-10.0.26200-SP0`
- **Core Libraries**:
  - `torch`: `2.12.1+cpu`
  - `transformers`: `5.12.1`
  - `sentence_transformers`: `5.6.0`
  - `faiss`: `1.14.3`
  - `rank_bm25`: `Installed`
  - `numpy`: `2.5.0`
  - `pandas`: `3.0.3`
  - `scipy`: `1.18.0`
  - `streamlit`: `1.58.0`
