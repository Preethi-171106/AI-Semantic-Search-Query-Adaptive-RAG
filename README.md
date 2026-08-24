# 📚 AI Powered Hybrid Semantic Search Engine with Query-Adaptive Neural Reranking

## 📌 Overview

**AI Powered Hybrid Semantic Search Engine** is a research-grade Information Retrieval (IR) and Retrieval-Augmented Generation (RAG) system combining lexical keyword matching (**BM25 Okapi**), dense semantic vector embeddings (**FAISS** + `all-MiniLM-L6-v2`), **Cross-Encoder Neural Reranking** (`cross-encoder/ms-marco-MiniLM-L-6-v2`), and **Query-Adaptive Routing** with **Google Gemini 2.5 Flash** for grounded question answering and empirical ablation analysis suitable for an IEEE research paper.

---

## 🏛️ Architecture: Two-Stage Query-Adaptive Retrieval Pipeline

```text
                           PDF Document
                                ↓
                   Recursive Character Chunking
                                ↓
        ┌───────────────────────────────────────────────┐
        ↓                                               ↓
  BM25 Indexing                                   FAISS Indexing
  (Okapi BM25)                                 (all-MiniLM-L6-v2)
        ↓                                               ↓
   Lexical Score                                  Semantic Score
        └───────────────────────┬───────────────────────┘
                                ↓
                      Min-Max Normalization
                                ↓
                          Hybrid Fusion
                            (α = 0.4)
                                ↓
                     Query Characteristic Analysis
                                ↓
               ┌────────────────┴────────────────┐
               ↓                                 ↓
       [High Agreement]                  [Low Agreement]
       (Agreement ≥ 0.60)                (Agreement < 0.60)
               ↓                                 ↓
      ⚡ Fast Hybrid Path               🔄 Cross-Encoder Path
      (Preserves exact syntax)        (cross-encoder/ms-marco-MiniLM-L-6-v2)
               ↓                                 ↓
               └────────────────┬────────────────┘
                                ↓
                        Final Top-K Chunks
                                ↓
                      Gemini 2.5 Flash RAG
                                ↓
                         Grounded Answer
```

---

## 🚀 Key Features

- **Dual-Engine Indexing**: Creates synchronized BM25 lexical and FAISS dense vector indexes over extracted PDF chunks.
- **Hybrid Score Fusion**: Normalizes scores to $[0, 1]$ and dynamically blends them using optimal weight $\alpha^* = 0.4$:
  $$\text{Hybrid Score} = \alpha \times \text{Semantic Score} + (1 - \alpha) \times \text{BM25 Score}$$
- **Query-Adaptive Routing (Stage 5)**: Computes BM25/FAISS Top-10 agreement ($\text{Agreement@10} = |\text{BM25}_{10} \cap \text{FAISS}_{10}| / 10$) and lexical confidence to selectively route queries to Fast Hybrid or Neural Cross-Encoder reranking without ground-truth label leakage.
- **Two-Stage Cross-Encoder Reranking**: Re-scores hybrid candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` for precise query-passage cross-attention scoring.
- **Multi-Mode Search**: Switch seamlessly between:
  1. `Hybrid Search` (calibrated $\alpha=0.4$ baseline)
  2. `🧠 Adaptive Hybrid Search` (query-adaptive selective reranking)
  3. `🔄 Hybrid + Reranker` (full two-stage neural reranking)
  4. `Semantic Search` (FAISS vector retrieval)
  5. `BM25 Keyword Search` (Okapi lexical retrieval)
- **Empirical IR Evaluation Framework**:
  - Precision@K ($K \in \{1, 3, 5, 10\}$)
  - Recall@K ($K \in \{1, 3, 5, 10\}$)
  - Mean Reciprocal Rank (MRR)
  - Reranking Rate (%) & Latency benchmarking
- **Agreement Threshold Sensitivity Sweep**: Evaluates decision thresholds $\text{Threshold} \in [0.1 \to 0.9]$.
- **Statistical Significance Testing**: Paired two-sided Wilcoxon signed-rank tests across all retrieval architectures.
- **Query Categorization & Analysis**: Detailed breakdowns across *Exact Keyword*, *Semantic*, *Mixed*, *Multi-term*, and *Challenging* queries.
- **Publication-Ready Visualizations**: 15 high-resolution (300 DPI) Matplotlib figures.
- **Streamlit Research Dashboard**: Interactive evaluation expander with real-time metric calculation, data preview, and CSV/image export buttons.
- **Grounded Gemini 2.5 Flash RAG**: Generates answers strictly conditioned on top-ranked hybrid/reranked retrieval results.
- **Persistent Search History**: Logs queries, confidence scores, mode, $\alpha$, candidate-$K$, top-$K$, query type, agreement, reranking used/reason, and answers to `search_history.csv`.

---

## 🛠️ Tech Stack

- **Language & Framework**: Python 3.11+, Streamlit
- **Document Processing**: PyPDF2, LangChain Text Splitters
- **Lexical Search**: `rank-bm25` (BM25Okapi)
- **Vector Search**: FAISS (`IndexFlatL2`), SentenceTransformers (`all-MiniLM-L6-v2`)
- **Neural Reranker**: CrossEncoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **LLM / RAG**: Google Gemini API (`gemini-2.5-flash`)
- **Data & Evaluation**: NumPy, Pandas, Scikit-Learn, SciPy (Wilcoxon tests), Matplotlib

---

## 📂 Project Structure

```text
AI-Powered-Semantic-Search-Engine/
├── app.py                         # Main Streamlit web application & Research Dashboard
├── requirements.txt               # Project dependencies
├── README.md                      # Complete documentation
├── .env                           # Configuration & GEMINI_API_KEY
├── modules/
│   ├── bm25_search.py             # BM25 tokenization, indexing, and scoring
│   ├── semantic_search.py         # FAISS vector indexing and dense retrieval
│   ├── hybrid_search.py           # Score normalization, hybrid fusion & breakdown
│   ├── reranker.py                # Cross-Encoder neural reranking module
│   ├── query_analyzer.py          # Query feature extraction & BM25/FAISS agreement
│   ├── adaptive_search.py         # Query-Adaptive selective neural reranking engine
│   └── history.py                 # Search history logging with adaptive routing fields
├── evaluation/
│   ├── dataset.json               # Verified ground-truth benchmark queries
│   ├── build_dataset.py           # Dataset curation and annotation tool
│   ├── evaluate.py                # IR metrics (Precision@K, Recall@K, MRR)
│   ├── alpha_experiment.py        # Alpha optimization sweep (0.0 to 1.0)
│   ├── reranker_experiment.py     # Candidate-K sweep, 4-way evaluation & Wilcoxon test
│   ├── adaptive_experiment.py     # Stage 5 Threshold sweep, 5-way evaluation & latency
│   ├── visualize_results.py       # Baseline publication charts (Matplotlib)
│   ├── reranker_visualizations.py # Reranker publication charts (Matplotlib)
│   ├── adaptive_visualizations.py # Adaptive publication charts (Matplotlib)
│   ├── run_experiment.py          # Single-command reproducible evaluation pipeline
│   └── results/                   # Generated CSVs, summary.json, and 15 PNG charts
├── tests/
│   ├── test_search.py             # Unit tests for hybrid search components
│   ├── test_pdf_e2e.py            # End-to-end PDF integration tests
│   ├── test_evaluation.py        # Evaluation metrics, alpha sweep, and persistence tests
│   ├── test_reranker.py          # Cross-Encoder reranker, candidate pool, and sorting tests
│   └── test_adaptive_search.py   # Query analyzer, agreement, and adaptive routing tests
└── Data/                          # PDF documents
```

---

## 📊 Experimental Results & Empirical Findings

### 1. Five-Way Retrieval Architecture Benchmark

| Architecture | Precision@5 | Recall@5 | MRR | Precision@1 | Recall@1 | Precision@10 | Recall@10 | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. BM25 Keyword Search** | 0.1778 | 0.5093 | 0.5126 | 0.3889 | 0.2037 | 0.1167 | 0.6574 | 2.1 ms |
| **2. FAISS Semantic Search** | 0.2000 | 0.4722 | 0.5181 | 0.3889 | 0.1852 | 0.1333 | 0.7130 | 12.8 ms |
| **3. Hybrid Search ($\alpha=0.4$)** | 0.2444 | 0.6852 | 0.6191 | 0.5000 | 0.2593 | 0.1389 | 0.7593 | 14.4 ms |
| **4. Full Cross-Encoder Reranker ($K=30$)** | **0.2778** | **0.7315** | 0.5617 | 0.3889 | 0.1852 | **0.1444** | **0.7870** | 877.6 ms |
| **5. Query-Adaptive Hybrid Search (Thresh=0.6)** | **0.2667** | **0.7037** | **0.6219** | **0.5000** | **0.2593** | **0.1444** | **0.7870** | **645.3 ms** |

---

### 2. Key Empirical Discoveries
1. **MRR Preservation with Quality Recovery:** Query-Adaptive retrieval achieves the **highest overall MRR (0.6219)** by preserving exact keyword ranking order on high-agreement queries while routing ambiguous and challenging queries to the Cross-Encoder.
2. **Computational Savings:** Reranks only **13 / 18 queries (72.22%)**, reducing average query latency by **26.5%** compared to full reranking.
3. **Statistical Significance:** Paired Wilcoxon signed-rank test vs Hybrid ($p=0.6741$) and vs Reranker ($p=0.2733$) shows stable ranking behavior without negative degradation.

---

## 🚀 Running the Full Experiment

```bash
# Run the complete end-to-end evaluation pipeline
python -m evaluation.run_experiment

# Or run the adaptive retrieval experiment specifically
python -m evaluation.adaptive_experiment
```

---

## 🧪 Running Automated Tests

```bash
# Run all 79 unit and integration tests across 9 test suites
python -m unittest discover tests

# Run scientific reproducibility validation suite
python -m evaluation.final_validation

# Generate consolidated research reports
python -m evaluation.research_report
```

---

## ▶️ Local Installation & Running

```bash
# 1. Clone repository
git clone https://github.com/your-username/AI-semantic-search-engine.git
cd AI-semantic-search-engine

# 2. Create and activate virtual environment
python -m venv venv
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# 3. Install production dependencies
pip install -r requirements.txt

# 4. Configure Gemini API Key
cp .env.example .env
# Edit .env and paste your GEMINI_API_KEY from https://aistudio.google.com/

# 5. Launch Streamlit Application & Research Dashboard
streamlit run app.py
```

---

## ☁️ Streamlit Cloud Deployment Instructions

1. **Push to GitHub**: Commit and push this repository to your GitHub account (make sure `.env` is ignored by `.gitignore`).
2. **Connect Streamlit Community Cloud**: Navigate to [share.streamlit.io](https://share.streamlit.io/) and log in with GitHub.
3. **New App Settings**:
   - **Repository**: `your-username/AI-semantic-search-engine`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. **Configure Secrets**:
   - In App Settings $\rightarrow$ **Secrets**, add:
     ```toml
     GEMINI_API_KEY = "your_gemini_api_key_here"
     ```
5. **Deploy**: Click **Deploy**. Streamlit Cloud will install `requirements.txt`, load `.streamlit/config.toml`, cache the models, and launch your live public application.

---

## 👩‍💻 Author & Research Citation

**Preethi** — AI Semantic Search Engineering Team  
*AI Semantic Search Engine — Query-Adaptive Hybrid Neural Retrieval with Grounded RAG*