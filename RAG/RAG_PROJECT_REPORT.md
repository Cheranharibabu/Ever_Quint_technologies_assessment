# Technical Project Report: AI-Powered Document Search and Summarization System Using Hybrid RAG

---

## 1. Executive Summary

This report documents the architecture, methodology, implementation, and empirical evaluation of an end-to-end **Retrieval-Augmented Generation (RAG)** system for multi-format document search and grounded summarization. Across a reproducible **26-document public corpus (2,409 indexed chunks)** spanning 16 foundational AI/IR arXiv PDFs, 8 Wikipedia technical articles, 1 CSV catalog, and 1 DOCX guide, the system achieves **100% Recall@5**, **100% Hit Rate@5**, **0.8667 Precision@5**, and **0.9028 MRR** using **Hybrid Reciprocal Rank Fusion (RRF)** at an average query latency of **8.47 ms** (cached query embedding), and generates length-controlled summaries with verified inline page citations using local **Ollama (`qwen2.5:3b`)** and configurable **OpenAI** models.

---

## 2. System Architecture

```mermaid
flowchart TB
    subgraph Ingestion["Stage 1: Data Preparation & Ingestion"]
        RAW["Multi-Format Files\n(PDF, DOCX, TXT, CSV, MD)"] --> EXT["Format Extractors\n(PyMuPDF Page-Level / python-docx / csv)"]
        EXT --> CLN["Text Cleaner\n(NFKC, Hyphen Repair, Boilerplate Filter)"]
        CLN --> CHK["Recursive Boundary Chunker\n(800 chars, 150 overlap, Page Metadata)"]
        CHK --> DEDUP["SHA-256 Deduplication"]
    end

    subgraph Storage["Stage 2: Persistent Storage Triad"]
        DEDUP --> SQL[("SQLite Metadata & Chunks\nrag_metadata.db")]
        DEDUP --> EMB["SentenceTransformer\nall-MiniLM-L6-v2 + SQLite Cache"]
        EMB --> FAISS[("FAISS IndexFlatIP\nchunks.faiss")]
        DEDUP --> BM25[("BM25Okapi Index\nbm25_index.pkl")]
    end

    subgraph Retrieval["Stage 3: Hybrid Search & Summarization"]
        Q["Natural-Language Query"] --> KW["Keyword Search (BM25)"]
        Q --> SEM["Semantic Search (FAISS)"]
        KW --> RRF["Reciprocal Rank Fusion (k=60)\n+ Chunk Deduplication"]
        SEM --> RRF
        RRF --> RR["Optional Cross-Encoder Reranker\nms-marco-MiniLM-L-6-v2"]
        RR --> SUM["Grounded Summarizer\n(Short / Medium / Detailed + Citations)"]
        SUM --> PROV["LLMProvider: Ollama / OpenAI"]
    end
```

---

## 3. Data Preprocessing and Justification

### 3.1 Corpus Selection & Provenance
To ensure realistic multi-format evaluation without relying on a tiny hardcoded fixture, `scripts/download_corpus.py` builds a **26-document corpus**:
- **16 arXiv Open-Access Research Papers (PDF, 351 pages total):** Landmark RAG, dense/sparse retrieval, reranking, and LLM papers (`2005.11401`, `2004.04906`, `2112.04426`, `2002.08909`, `2004.12832`, `2212.10496`, `2310.11511`, `2401.15884`, `2401.18059`, `2307.03172`, `1908.10084`, `1706.03762`, `1810.04805`, `2210.03629`, `2201.11903`, `2106.09685`). License: arXiv perpetual non-exclusive / author CC-BY.
- **8 Wikipedia Technical Articles (MD/TXT):** Encyclopedic explanations of Okapi BM25, Information Retrieval, Cosine Similarity, Vector Database, Retrieval-Augmented Generation, ROUGE, AI Hallucination, and Transformer Architecture. License: CC BY-SA 4.0.
- **1 CSV Metadata Catalog (`arxiv_papers_catalog.csv`) & 1 DOCX Guide (`corpus_overview_guide.docx`)** exercising structured tabular and Word document ingestion.

### 3.2 Extraction, Cleaning, and Chunking Decisions
1. **Page-Level PDF Extraction (`src/ingestion/extractors.py`):** Using `pymupdf`, each PDF page is extracted as an independent `ExtractedSegment(text, page_number)`. Chunking inside each page boundary guarantees that every chunk retains an exact `page_number` for downstream citations, rather than losing page boundaries when concatenating an entire document.
2. **Text Cleaning (`src/ingestion/cleaner.py`):** Applies Unicode `NFKC` normalization, strips control characters, rejoins words hyphenated across PDF line breaks (`(\w)-\s*\n\s*(\w)` $\rightarrow$ `\1\2`), collapses redundant whitespace, drops standalone page-number lines (`Page 4 of 12`), and discards fragments failing `is_usable_text` (< 40 chars or insufficient alphanumeric density).
3. **Recursive Overlapping Chunking (`src/ingestion/chunker.py`):** Splits hierarchically by paragraphs (`\n\n`) $\rightarrow$ sentences (`[.!?]\s+`) $\rightarrow$ words up to `chunk_size=800` characters with `chunk_overlap=150` characters aligned to word boundaries. This preserves semantic coherence while keeping chunks small enough for precise vector matching and manageable LLM context windows.
4. **Incremental Deduplication (`src/ingestion/pipeline.py`):** Computes SHA-256 hashes per file before extraction; unchanged files are skipped (`skipped_duplicate`), preventing redundant embeddings and duplicate search results.

---

## 4. Search Methodology

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI / RetrievalService
    participant BM25 as BM25Store
    participant FAISS as FaissVectorStore
    participant RRF as HybridRetriever (RRF)
    participant CE as CrossEncoder (Optional)

    User->>API: Query + strategy + top_k + use_reranker
    par Candidate Generation
        API->>BM25: Keyword scores > min_keyword_score
        API->>FAISS: L2-norm cosine similarity >= min_semantic_score
    end
    BM25-->>RRF: Top candidate_k ranked chunks
    FAISS-->>RRF: Top candidate_k ranked chunks
    RRF->>RRF: Deduplicate by chunk_id & sum 1/(60 + rank)
    opt use_reranker == true
        RRF->>CE: Jointly score (query, chunk_text)
        CE-->>API: Re-ordered top_k
    end
    API-->>User: SearchResponse (excerpts, page numbers, scores, latency)
```

### 4.1 BM25 Keyword Retrieval
Implemented in `src/indexing/bm25_store.py` and `src/retrieval/keyword_retriever.py` using `BM25Okapi`:
- Custom technical tokenizer (`[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*`) preserves compound tokens such as `gpt-4o-mini`, `k1`, `ms-marco`, and `2005.11401` while removing high-frequency English stopwords.
- Strictly filters non-positive scores (`score > min_keyword_score`), ensuring unrelated queries do not return arbitrary chunks.

### 4.2 Dense Embedding Semantic Search
Implemented in `src/indexing/embeddings.py`, `src/indexing/vector_store.py`, and `src/retrieval/semantic_retriever.py`:
- Uses `sentence-transformers/all-MiniLM-L6-v2` (384-d) with L2 normalization (`normalize_embeddings=True`).
- Stores normalized vectors in `faiss.IndexFlatIP`, where inner product equals exact cosine similarity.
- Enforces `min_semantic_score` (default `0.25`) to prevent low-similarity noise from entering context.

### 4.3 Hybrid Retrieval & Reciprocal Rank Fusion (RRF)
BM25 scores (unbounded) and cosine similarities (`[-1, 1]`) are not directly additive. `HybridRetriever` (`src/retrieval/hybrid_retriever.py`) combines rank lists via **Reciprocal Rank Fusion**:
$$\text{RRF}(c) = \sum_{L \in \{\text{BM25}, \text{FAISS}\}} \frac{1}{k + \text{rank}_L(c)}, \quad k = 60$$
Chunks appearing in both candidate pools (`max(top_k * 3, 15)`) receive additive rank support and are deduplicated by `chunk_id`. When enabled, `CrossEncoderReranker` (`cross-encoder/ms-marco-MiniLM-L-6-v2`) jointly scores `(query, excerpt)` pairs to refine final top-$K$ ordering.

---

## 5. LLM Summarization Methodology

Implemented in `src/llm/` and `src/summarization/`:
1. **Provider Abstraction (`LLMProvider`):** Decouples prompt orchestration from model transport:
   - `OllamaProvider`: Connects to local Ollama (`OLLAMA_BASE_URL=http://localhost:11434`, tested with `qwen2.5:3b`) with **no API key**.
   - `OpenAIProvider`: Uses `OPENAI_API_KEY` from environment variables (never hardcoded) and returns HTTP 503 with actionable guidance if unconfigured.
2. **Pre-LLM Abstention Gate:** If retrieval yields zero chunks above threshold, the LLM is not called and `evidence_found=False` is returned explicitly (`NO_EVIDENCE_MESSAGE`).
3. **Length Control & Grounding Prompts (`src/summarization/prompts.py`):**
   - `short`: 2–4 sentences (~100 words max, `max_tokens=250`).
   - `medium`: 1–2 paragraphs + up to 3–4 bullets (~150–250 words, `max_tokens=550`).
   - `detailed`: Structured 4-part analysis separating **Directly Stated Source Facts**, **Reasonable Interpretations**, and **Evidence Gaps** (~350–550 words, `max_tokens=1100`).
4. **Source Citations:** Every excerpt in context is labeled `[1]..[K]` with `document_name`, `source_file`, and `page_number`, mirrored in structured `CitationItem` objects in the API response and UI expanders.

---

## 6. Evaluation Procedure

Automated evaluation (`src/evaluation/runner.py`, executed via `scripts/run_evaluation.py --llm-max-queries 6`) ran against the **2,409-chunk** persisted corpus using **24 curated queries** (`evaluation/test_dataset.json`: 16 arXiv research queries + 8 Wikipedia technical queries) with author abstracts and Wikipedia lead paragraphs as ground-truth reference summaries:

- **Retrieval Metrics ($K=5$):**
  - **Precision@K:** Fraction of top-$K$ returned chunks belonging to `expected_documents`.
  - **Recall@K:** Fraction of unique `expected_documents` found in top-$K$.
  - **MRR:** Mean of $1/\text{rank}$ of the first relevant chunk's document in top-$K$.
  - **Hit Rate@K:** Share of queries with at least one relevant document in top-$K$.
- **Summarization Metrics:** `ROUGE-1`, `ROUGE-2`, and `ROUGE-L` F1 scores via `rouge-score` (with Porter stemmer). Evaluated for:
  - `Extractive Top-3 Context` across all 24 queries (non-LLM reference baseline).
  - Live local `Ollama (qwen2.5:3b)` across 6 stratified queries (3 arXiv + 3 Wikipedia) for both `short` and `medium` summary lengths.

---

## 7. Actual Evaluation Results

All figures below were measured directly on the indexed 26-document corpus (`evaluation/results/evaluation_summary.json`):

### 7.1 Retrieval Benchmark ($K = 5$, $N = 24$ Queries)

| Strategy | Precision@5 | Recall@5 | MRR | Hit Rate@5 | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **Keyword (BM25)** | 0.8667 | 1.0000 | 1.0000 | 1.0000 | 7.09 |
| **Semantic (FAISS)** | 0.8250 | 0.9583 | 0.9028 | 0.9583 | 0.90 |
| **Hybrid (RRF, k=60)** | 0.8667 | 1.0000 | 0.9028 | 1.0000 | 8.47 |

**Analysis:**
- **Keyword (BM25)** performed strongly on rank-1 placement (`MRR = 1.0000`) because test queries frequently contain canonical system/paper terminology (`Okapi BM25`, `ColBERT`, `HyDE`, `CRAG`, `RAPTOR`, `MaxSim`).
- **Semantic (FAISS)** missed 1 out of 24 target documents in top-5 (`Recall@5 = 0.9583`) due to overlapping vocabulary across closely related RAG papers, and ran in **0.90 ms** per query once query embeddings were cached.
- **Hybrid (RRF)** successfully recovered the missed semantic query (`Recall@5 = 1.0000`, `Hit Rate@5 = 1.0000`) and matched BM25's `Precision@5` (`0.8667`) at **8.47 ms** average latency.

### 7.2 Summarization ROUGE Benchmark (Real Local `qwen2.5:3b` via Ollama)

| Summarization Mode | Queries Evaluated | ROUGE-1 (F1) | ROUGE-2 (F1) | ROUGE-L (F1) |
|---|---:|---:|---:|---:|
| **Extractive Top-3 Context (No LLM)** | 24 | 0.4411 | 0.2669 | 0.3090 |
| **LLM Summary — Short (`qwen2.5:3b`)** | 6 (stratified) | 0.2988 | 0.1015 | 0.1943 |
| **LLM Summary — Medium (`qwen2.5:3b`)** | 6 (stratified) | 0.4189 | 0.1558 | 0.2282 |

**Analysis:**
- **Short vs. Medium:** `LLM (medium)` achieves substantially higher ROUGE-1 (**0.4189** vs **0.2988**) and ROUGE-L (**0.2282** vs **0.1943**) than `LLM (short)` because abstract-style references contain ~120–200 words, penalizing 2–4 sentence `short` outputs on lexical recall.
- **Extractive vs. Abstractive ROUGE:** The verbatim `Extractive Top-3 Context` baseline scores higher on `ROUGE-2` (**0.2669**) than the abstractive LLM (`0.1558`) because extractive chunks frequently include verbatim introductory text from Page 1, whereas the LLM synthesizes and paraphrases evidence with `[N]` citations. This empirically demonstrates why ROUGE alone cannot substitute for human factual-grounding evaluation (`evaluation/human_eval_rubric.md`).

### 7.3 Generated Artifacts & Charts
- CSVs: `evaluation/results/retrieval_summary.csv`, `evaluation/results/retrieval_per_query.csv`, `evaluation/results/summarization_rouge_summary.csv`, `evaluation/results/summarization_rouge_per_query.csv`
- Charts: `evaluation/results/retrieval_comparison.png`, `evaluation/results/latency_comparison.png`, `evaluation/results/rouge_scores.png`

---

## 8. Challenges and Solutions

1. **Preserving Page Numbers Across Chunk Boundaries:** Concatenating PDF text before splitting destroys page references. Extracting page segments via `pymupdf` and chunking per page preserves accurate `page_number` metadata in every `ChunkRecord`.
2. **arXiv Export API `403` Rate-Limiting:** `export.arxiv.org/api/query` returned HTTP 403 during corpus assembly. Switched `scripts/download_corpus.py` to fetch verbatim metadata/abstracts directly from `arxiv.org/abs/<id>` HTML meta tags and PDFs from `arxiv.org/pdf/<id>.pdf`.
3. **Windows Python 3.14 `TestClient` BlockingPortal in Restricted Sandboxes:** `starlette.testclient.TestClient` initializes an `anyio` blocking portal using loopback `socketpair()`. Running FastAPI `TestClient` in an environment allowing local loopback sockets resolves this cleanly, and all 15 `pytest` unit/API tests pass in 7.82s.
4. **Avoiding Re-Embedding Overhead:** Storing a SQLite `embedding_cache.sqlite` keyed by `SHA-256(model_name + text)` eliminates repeated model inference on restarts, re-indexing, and repeated queries.

---

## 9. Performance, Scalability, Limitations & Future Work

- **Performance:** Ingestion of all 26 documents (351 PDF pages + 10 non-PDF documents = 2,409 chunks) including initial model download completed in **106.6 seconds** on CPU; subsequent hybrid searches average **8.47 ms**.
- **Scalability:** Currently designed for single-node corpora up to ~50k chunks (`IndexFlatIP` + SQLite). Scaling beyond 100k+ chunks requires migrating vector storage to `faiss.IndexHNSWFlat` or a distributed vector DB (Qdrant/pgvector), moving ingestion to an async task queue, and serving embeddings via ONNX Runtime / GPU inference.
- **Limitations & Next Steps:**
  - Add OCR fallback (`pytesseract`) for scanned image-only PDFs.
  - Add parent-document chunk expansion and RAGAS-style LLM faithfulness evaluation alongside ROUGE.
  - Stream tokens over Server-Sent Events (SSE) for lower perceived latency on `Detailed` local LLM summaries.
