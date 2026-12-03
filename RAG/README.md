# AI-Powered Document Search and Summarization System (Hybrid RAG)

An end-to-end Retrieval-Augmented Generation (RAG) platform combining **Okapi BM25 keyword retrieval**, **FAISS dense semantic search**, **Reciprocal Rank Fusion (RRF)**, optional **Cross-Encoder reranking**, and **grounded LLM summarization** with configurable summary lengths and page-level citations.

---

## 1. Project Introduction

Organizations and researchers work across dense, multi-format document repositories (`PDF`, `DOCX`, `TXT`, `CSV`, `MD`). Traditional keyword search struggles with paraphrased questions, while standalone LLMs hallucinate facts or lack access to private/recent documents.

This project implements a complete, modular, persistent Hybrid RAG application featuring:
- A **FastAPI** backend exposing REST endpoints for ingestion, search, grounded summarization, and evaluation.
- A **Streamlit** multi-page UI for document management, search (with suggestions and pagination), summarization, and evaluation analytics.
- Reproducible **public corpus tooling**, automated **IR + ROUGE evaluation**, and a **pytest** test suite.

## 2. Problem Statement

- Searching large technical collections using only lexical matching misses conceptually equivalent terminology.
- Using only dense embeddings misses exact acronyms, symbols, identifiers, or rare hyperparameters.
- Using an LLM without strict retrieval evidence leads to ungrounded claims and unverifiable answers.

## 3. Objectives

1. Ingest and normalize multi-format documents (`PDF`, `DOCX`, `TXT`, `CSV`, `MD`) while preserving source file and page-number provenance.
2. Persist document metadata, chunk text, embedding caches, FAISS vector indices, and BM25 indices across restarts with SHA-256 deduplication.
3. Support and compare **Keyword (BM25)**, **Semantic (FAISS)**, and **Hybrid (RRF + optional Cross-Encoder reranking)** retrieval strategies.
4. Generate **Short**, **Medium**, and **Detailed** summaries strictly grounded in retrieved excerpts with inline `[N]` citations and explicit abstention when evidence is missing.
5. Provide a provider abstraction supporting both cloud **OpenAI** models and local **Ollama** models (no API key required).
6. Quantitatively evaluate retrieval (`Precision@K`, `Recall@K`, `MRR`, `Hit Rate@K`) and summarization (`ROUGE-1`, `ROUGE-2`, `ROUGE-L`) against a reproducible benchmark corpus.

## 4. System Architecture

```mermaid
flowchart LR
    U[User / Streamlit UI] -->|REST JSON / Multipart| API[FastAPI Backend]
    API --> ING[Ingestion Pipeline]
    ING --> EXT[PyMuPDF / DOCX / CSV / MD / TXT]
    EXT --> CLN[Cleaner & Recursive Chunker]
    CLN --> SQL[(SQLite Metadata & Chunks)]
    CLN --> EMB[SentenceTransformer + SQLite Cache]
    EMB --> FAISS[(FAISS IndexFlatIP)]
    CLN --> BM25[(BM25Okapi Index)]

    API --> RET[Retrieval Service]
    RET --> KW[Keyword Retriever - BM25]
    RET --> SEM[Semantic Retriever - FAISS]
    KW --> RRF[Hybrid RRF Fusion + Dedup]
    SEM --> RRF
    RRF --> RERANK[Optional Cross-Encoder Reranker]

    API --> SUM[Summarization Service]
    RERANK --> SUM
    SUM --> LLM{LLMProvider}
    LLM --> OLLAMA[Ollama Local Service]
    LLM --> OPENAI[OpenAI API]
```

## 5. Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ (verified on Python 3.14.9) |
| Backend API | FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| User Interface | Streamlit, Pandas |
| Document Extraction | PyMuPDF (`pymupdf`), `python-docx`, Python `csv` |
| Embeddings & Reranker | `sentence-transformers` (`all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`) |
| Vector & Lexical Search | `faiss-cpu` (`IndexFlatIP`), `rank-bm25` (`BM25Okapi`) |
| Metadata & Caching | SQLite (`rag_metadata.db`, `embedding_cache.sqlite`) |
| LLM Providers | `ollama` (local), `openai` (cloud) |
| Evaluation & Charts | `rouge-score`, `matplotlib`, `pandas` |
| Testing | `pytest`, FastAPI `TestClient` |

## 6. Project Folder Structure

```text
RAG/
├── .env.example
├── requirements.txt
├── README.md
├── RAG_PROJECT_REPORT.md
├── INTERVIEW_PREPARATION.md
├── data/
│   ├── corpus_manifest.json          # Dataset URLs, licenses, and provenance
│   ├── raw/                          # Downloaded corpus & user uploads
│   └── storage/                      # Persistent SQLite DB, FAISS, BM25, embedding cache
├── evaluation/
│   ├── test_dataset.json             # Evaluation queries, expected docs, reference summaries
│   ├── human_eval_rubric.md          # Human evaluation rubric & scoring worksheet
│   └── results/                      # Exported CSVs, JSON summary, PNG comparison charts
├── scripts/
│   ├── download_corpus.py            # Reproducible arXiv + Wikipedia + CSV/DOCX corpus builder
│   ├── ingest_corpus.py              # CLI batch document ingestion
│   └── run_evaluation.py             # CLI retrieval + ROUGE evaluation runner
├── src/
│   ├── config.py                     # Settings & environment configuration
│   ├── container.py                  # Dependency wiring & singleton lifecycle
│   ├── logging_config.py             # Structured logging
│   ├── models/schemas.py             # Request/response & domain schemas
│   ├── storage/metadata_store.py     # SQLite metadata & chunk store
│   ├── ingestion/                    # extractors.py, cleaner.py, chunker.py, pipeline.py
│   ├── indexing/                     # embeddings.py, vector_store.py, bm25_store.py
│   ├── retrieval/                    # keyword, semantic, hybrid RRF, reranker, service
│   ├── llm/                          # base.py, openai_provider.py, ollama_provider.py, factory.py
│   ├── summarization/                # prompts.py, summarizer.py
│   ├── evaluation/                   # metrics.py, runner.py, charts.py
│   └── api/                          # main.py, routes.py
├── ui/
│   └── app.py                        # 5-page Streamlit application
└── tests/
    ├── conftest.py
    ├── test_chunking_cleaning.py
    ├── test_ingestion.py
    ├── test_retrieval.py
    ├── test_llm_summarization.py
    ├── test_evaluation.py
    └── test_api.py
```

## 7. Installation Instructions

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template
Copy-Item .env.example .env
```

*(On Linux/macOS, activate with `source .venv/bin/activate` and copy `.env.example` to `.env`.)*

## 8. Environment Variable Configuration

Edit `.env` (never commit `.env` or real secrets):

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | Active default provider: `gemini`, `ollama`, or `openai` |
| `GEMINI_API_KEY` | `""` | Google Gemini API key (`GOOGLE_API_KEY` also accepted) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model ID |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Local Ollama endpoint (no API key needed) |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Local Ollama model tag (e.g., `qwen2.5:3b`, `llama3.2`) |
| `OPENAI_API_KEY` | `""` | OpenAI secret key (required only when using `openai`) |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | SentenceTransformer embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-Encoder reranker model |
| `CHUNK_SIZE` | `800` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlapping characters between adjacent chunks |
| `DEFAULT_TOP_K` | `5` | Default retrieved chunks per query |
| `MIN_SEMANTIC_SCORE` | `0.25` | Minimum cosine similarity threshold |
| `RRF_K` | `60` | Reciprocal Rank Fusion damping constant |

## 9. Dataset Download and Preparation

The reproducible corpus downloader fetches **26 publicly available documents** across all supported formats:
- **16 arXiv Research Papers (PDF):** Foundational RAG, IR, and LLM papers (`2005.11401` RAG, `2004.04906` DPR, `2112.04426` RETRO, `2002.08909` REALM, `2004.12832` ColBERT, `2212.10496` HyDE, `2310.11511` Self-RAG, `2401.15884` CRAG, `2401.18059` RAPTOR, `2307.03172` Lost in the Middle, `1908.10084` Sentence-BERT, `1706.03762` Attention Is All You Need, `1810.04805` BERT, `2210.03629` ReAct, `2201.11903` Chain-of-Thought, `2106.09685` LoRA). License: arXiv non-exclusive distribution / author CC-BY.
- **8 Wikipedia Technical Articles (MD/TXT):** Okapi BM25, Information Retrieval, Cosine Similarity, Vector Database, Retrieval-Augmented Generation, ROUGE, AI Hallucination, Transformer Architecture. License: CC BY-SA 4.0.
- **1 CSV Metadata Catalog & 1 DOCX Corpus Guide** generated from the fetched metadata.

Run:
```powershell
.venv\Scripts\python.exe scripts\download_corpus.py
```
This writes source files to `data/raw/`, provenance details to `data/corpus_manifest.json`, and 24 ground-truth evaluation queries + reference abstracts to `evaluation/test_dataset.json`.

## 10. Document Ingestion Instructions

Ingest the downloaded corpus (or any directory of `.pdf`, `.docx`, `.txt`, `.csv`, `.md` files):
```powershell
.venv\Scripts\python.exe scripts\ingest_corpus.py
```
Options:
- `--dir <path>`: ingest a custom directory.
- `--force`: force re-indexing even if a document's SHA-256 hash is already stored.

You can also upload documents directly in the **Document Management** page of the Streamlit UI or via `POST /documents/upload`.

## 11. How to Run FastAPI

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

## 12. How to Run Streamlit

In a second terminal (while FastAPI is running):
```powershell
.venv\Scripts\python.exe -m streamlit run ui\app.py
```
Open `http://localhost:8501` in your browser.

## 13. How to Configure Gemini or OpenAI

**Google Gemini (Default in `.env`):**
1. Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=AIza...` in `.env` (never hardcode keys in source code).
2. Optionally change `GEMINI_MODEL=gemini-2.5-flash` (or `gemini-2.5-pro`).

**OpenAI:**
1. Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY=sk-...` in `.env`.
2. Optionally change `OPENAI_MODEL=gpt-4o-mini` (or `gpt-4o`).
3. You can switch between `gemini`, `ollama`, and `openai` per-request in the Streamlit **AI Summarization** tab or `POST /summarize`.

## 14. How to Configure Ollama (Local LLM)

1. Install Ollama from `https://ollama.com` and pull a local model:
   ```powershell
   ollama pull qwen2.5:3b
   ```
2. Ensure the local Ollama server is running (`ollama serve`, listening on `http://localhost:11434`).
3. Set `LLM_PROVIDER=ollama`, `OLLAMA_BASE_URL=http://localhost:11434`, and `OLLAMA_MODEL=qwen2.5:3b` in `.env`. No API key is required.

## 15. How to Execute Evaluations

```powershell
# Full evaluation (Retrieval across all 24 queries + Live LLM ROUGE across stratified queries)
.venv\Scripts\python.exe scripts\run_evaluation.py --llm-max-queries 6

# Retrieval + Extractive baseline only (no LLM required)
.venv\Scripts\python.exe scripts\run_evaluation.py --no-llm
```
Outputs saved to `evaluation/results/`:
- `retrieval_summary.csv` & `retrieval_per_query.csv`
- `summarization_rouge_summary.csv` & `summarization_rouge_per_query.csv`
- `evaluation_summary.json`
- `retrieval_comparison.png`, `latency_comparison.png`, `rouge_scores.png`

Run automated tests:
```powershell
.venv\Scripts\python.exe -m pytest -v
```

## 16. API Endpoint Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health, index counts, Ollama/OpenAI readiness |
| `GET` | `/stats` | Corpus & index statistics |
| `POST` | `/documents/upload` | Multipart upload + incremental ingestion |
| `POST` | `/documents/ingest` | Batch ingest from server directory |
| `GET` | `/documents` | List indexed & failed documents |
| `POST` | `/documents/reindex` | Rebuild FAISS and BM25 indexes from SQLite chunks |
| `DELETE` | `/documents/{document_id}` | Delete document and rebuild indexes |
| `GET` | `/search/suggestions` | Dynamic + curated query suggestions |
| `POST` | `/search` | Search with `keyword`, `semantic`, or `hybrid` (+ optional reranker) |
| `POST` | `/summarize` | Grounded RAG summary (`short`, `medium`, `detailed`) with citations |
| `GET` | `/evaluation/results` | Latest evaluation metrics & chart paths |
| `GET` | `/evaluation/charts/{chart_name}` | Retrieve evaluation PNG chart |

## 17. Sample Queries and Expected Usage

- **Exact-Term / Acronym Query (BM25 / Hybrid):** `"What is the Okapi BM25 ranking function and how do k1 and b parameters control term frequency?"` → Retrieves `wiki_okapi_bm25` and explains $k_1$ saturation and $b$ length normalization with `[1]` citation.
- **Conceptual Query (Semantic / Hybrid):** `"Why do large language models miss facts located in the middle of long prompts?"` → Retrieves `arxiv_2307_03172_lost_in_the_middle` with PDF page citations.
- **Out-of-Corpus Query (Abstention):** `"What is the 2026 FIFA World Cup final score?"` → Returns `evidence_found: false` with a clear statement that the information was not found in the indexed documents.

## 18. Limitations

- Image-only scanned PDFs without embedded text require an OCR step (not enabled by default).
- `faiss.IndexFlatIP` performs exact search; corpora exceeding ~100k chunks should migrate to `IndexHNSWFlat` or `IndexIVFFlat`.
- ROUGE measures lexical overlap against a single reference abstract and does not verify factual correctness on its own (see `evaluation/human_eval_rubric.md`).

## 19. Future Improvements

- Add OCR fallback (`pytesseract`) for scanned PDFs.
- Implement parent-child (small-to-big) chunk retrieval for richer surrounding context.
- Add token streaming (SSE) for `/summarize` and LLM-as-a-Judge faithfulness scoring.
