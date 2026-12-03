# Interview Preparation Guide — Hybrid RAG Document Search & Summarization System

This guide explains the implemented system in clear, practical terms grounded directly in the codebase (`src/`, `ui/`, `scripts/`, `evaluation/`, `tests/`).

---

## 1. Project Explanation in Simple Language

Imagine a research library with dozens of long technical PDFs, reports, spreadsheets, and notes. A standard LLM on its own either does not know what is inside your private files or may hallucinate plausible-sounding answers.

This project builds an **AI-powered search and summarization assistant** over your own document collection:
1. It reads uploaded or corpus files (`PDF`, `DOCX`, `TXT`, `CSV`, `MD`), cleans noisy formatting, splits them into overlapping passages while keeping track of the file name and exact page number, and stores them permanently.
2. When you ask a question, it runs **two complementary search engines** at once: a **keyword matcher (BM25)** for exact terms/acronyms and a **semantic meaning searcher (FAISS + embeddings)** for paraphrases and concepts, then merges their rankings using **Reciprocal Rank Fusion (RRF)** (with optional **Cross-Encoder reranking**).
3. It passes only those top retrieved excerpts to an LLM (**OpenAI** or local **Ollama**) with strict instructions to summarize at your chosen length (**Short**, **Medium**, or **Detailed**), cite sources inline (`[1]`, `[2]`), and refuse to guess if the documents do not contain the answer.

---

## 2. Problem This Project Solves

- **Information Overload:** Manually scanning hundreds of PDF pages for a specific mechanism or comparison is slow.
- **Keyword-Only Search Failures:** Traditional search misses conceptually related passages when wording differs (e.g., querying *"why models ignore text in the middle"* vs a paper saying *"U-shaped performance curve over long context windows"*).
- **Semantic-Only Search Failures:** Pure vector search can miss exact identifiers, hyperparameters, or acronyms (e.g., `k1`, `b`, `MaxSim`, `2005.11401`, `ROUGE-L`).
- **LLM Hallucination & Lack of Provenance:** Standalone LLMs invent citations or mix training knowledge with document claims. Grounded RAG anchors every claim to retrieved chunks and page numbers.

---

## 3. Why RAG Is Used (Instead of Fine-Tuning or Prompt Stuffing)

- **Fresh & Dynamic Knowledge:** Adding or deleting documents in `IngestionPipeline` updates the SQLite + FAISS + BM25 stores immediately without retraining weights.
- **Verifiability & Citations:** Every generated summary links back to exact `document_name`, `source_file`, `page_number`, and `chunk_id`.
- **Cost & Context Efficiency:** Only the top-$K$ relevant chunks enter the LLM context window, avoiding context-limit overflow and reducing latency/cost.
- **Why Not Fine-Tuning?** Fine-tuning encodes static patterns into weights, cannot easily delete/update single documents, does not provide page-level provenance, and does not solve runtime knowledge grounding.

---

## 4. Why BM25 and Semantic Search Are Combined

| Dimension | Keyword Search (`BM25Okapi`) | Semantic Search (`SentenceTransformers` + `FAISS`) |
|---|---|---|
| **Strengths** | Exact acronyms (`RRF`, `BM25`, `LoRA`), error codes, names, rare terms | Synonyms, paraphrased questions, conceptual similarity |
| **Weaknesses** | Misses synonyms ("car" vs "automobile") | Can dilute rare exact keywords in fixed-size embeddings |
| **Scoring** | Unbounded TF-IDF-like BM25 score (`k1`, `b`) | Bounded cosine similarity (`-1` to `1` via L2-normalized inner product) |

Combining both in `HybridRetriever` captures both lexical precision and semantic recall.

---

## 5. What Embeddings Are

Embeddings (`src/indexing/embeddings.py`) map variable-length text chunks into fixed-dimensional dense vectors (e.g., 384 dimensions for `sentence-transformers/all-MiniLM-L6-v2`). Semantically similar passages lie close together in vector space. Because we L2-normalize vectors (`normalize_embeddings=True`), inner product equals cosine similarity:
$$\cos(\theta) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \|\mathbf{d}\|} = \mathbf{q}_{\text{norm}} \cdot \mathbf{d}_{\text{norm}}$$
We cache computed embeddings in SQLite (`embedding_cache.sqlite`) keyed by `SHA-256(model_name + text)` so unchanged chunks are never re-encoded.

---

## 6. How Chunking Works

Implemented in `src/ingestion/chunker.py`:
- PDF extraction (`src/ingestion/extractors.py` via PyMuPDF) keeps each page as a separate `ExtractedSegment(text, page_number)`.
- Text cleaning (`src/ingestion/cleaner.py`) normalizes Unicode (`NFKC`), removes control characters, repairs hyphenated line breaks (`retriev-\nal` $\rightarrow$ `retrieval`), strips standalone page-number lines, and filters unusable fragments.
- Recursive boundary-aware splitting groups paragraphs $\rightarrow$ sentences $\rightarrow$ words up to `chunk_size` (default 800 chars) with `chunk_overlap` (default 150 chars) at word boundaries so facts split across boundaries are not lost.
- Every `ChunkRecord` retains `chunk_id`, `document_id`, `document_name`, `source_file`, `page_number`, and `chunk_index`.

---

## 7. How FAISS Works

`FaissVectorStore` (`src/indexing/vector_store.py`) uses `faiss.IndexFlatIP(dim)` over L2-normalized float32 vectors:
- `IndexFlatIP` performs exact inner-product search (equivalent to exact cosine similarity after L2 normalization), avoiding approximate index recall loss for corpora up to tens of thousands of chunks.
- The index binary (`chunks.faiss`) and ordered `chunk_id` mapping (`chunks.ids.json`) persist to disk in `data/storage/` so restarts load instantaneously without re-embedding.
- On document deletion or forced re-indexing, `IngestionPipeline` deletes the document from SQLite (`ON DELETE CASCADE` removes its chunks) and rebuilds FAISS + BM25 cleanly from remaining chunks (reusing cached vectors!).

---

## 8. How Hybrid Retrieval Works

In `src/retrieval/hybrid_retriever.py`:
1. Fetches candidate pools (`max(top_k * 3, 15)`) independently from `KeywordRetriever` (BM25) and `SemanticRetriever` (FAISS).
2. Deduplicates results by `chunk_id` using a dictionary keyed by `chunk_id`.
3. Fuses rankings using Reciprocal Rank Fusion (RRF), preserves both `keyword_score` and `semantic_score` for transparency, sorts descending by fused score, and returns the top-$K$ unique chunks.

---

## 9. What Reciprocal Rank Fusion (RRF) Does

BM25 scores (e.g., `0.0` to `25.0+`) and cosine similarities (`0.25` to `0.95`) live on incompatible scales. Instead of brittle min-max score normalization, RRF fuses **rank positions**:
$$\text{RRF}(d) = \sum_{r \in \{\text{BM25}, \text{Semantic}\}} \frac{1}{k + \text{rank}_r(d)}$$
with default $k = 60$ (`RRF_K=60`).
- **Why $k=60$?** It dampens the dominance of rank-1 outliers while rewarding chunks that rank consistently well in **both** keyword and semantic lists.
- **Scale-invariant:** Works out of the box without tuning dataset-specific weights.

---

## 10. Why Reranking Is Useful

Bi-encoders (`all-MiniLM-L6-v2`) encode query and chunk **separately**, which is fast ($O(1)$ query encode + vector lookup) but cannot model fine-grained token-to-token cross-attention between the query and passage.

`CrossEncoderReranker` (`src/retrieval/reranker.py`, `cross-encoder/ms-marco-MiniLM-L-6-v2`) is a two-stage pattern:
- **Stage 1 (Fast Recall):** Retrieve `2 * top_k` candidates using BM25/FAISS/Hybrid.
- **Stage 2 (High Precision):** Score each `(query, chunk_text)` pair jointly through the Cross-Encoder and return the top-$K$.
It is lazy-loaded and toggleable (`use_reranker=True/False`) to balance latency vs precision.

---

## 11. How Hallucinations Are Reduced

1. **Retrieval Threshold Filtering:** `SemanticRetriever` drops chunks below `MIN_SEMANTIC_SCORE` (default `0.25`) and `KeywordRetriever` drops non-positive BM25 scores (`> 0.0`).
2. **Pre-LLM Abstention Gate:** In `SummarizationService`, if zero chunks pass retrieval thresholds, the LLM is **not called**; the system returns `evidence_found=False` with an explicit unavailability message (`NO_EVIDENCE_MESSAGE`).
3. **Strict Grounding System Prompt:** Instructs the LLM to answer *only* from `[1]..[K]` excerpts, never invent external facts, explicitly state missing information, and separate **Source Facts** from **Reasonable Interpretations**.
4. **Low Temperature:** Default `LLM_TEMPERATURE=0.1` minimizes creative drift.

---

## 12. How Source Citations Work

- Each chunk carries `document_id`, `document_name`, `source_file`, `page_number`, and `chunk_id` from ingestion time.
- `format_context_block` numbers each retrieved excerpt (`[1]`, `[2]`, ...) with its document name and page number.
- The LLM is instructed to cite `[1]`, `[2]` inline, and `SummarizationService` returns structured `CitationItem` objects alongside the summary so the UI and API consumers can inspect the exact excerpt and page number for every citation.

---

## 13. Why ROUGE Is Used (and Its Limitations)

- **Why ROUGE:** `rouge-score` (`ROUGE-1` unigram overlap, `ROUGE-2` bigram overlap, `ROUGE-L` longest common subsequence) provides fast, reproducible, reference-based lexical overlap benchmarks against ground-truth abstracts/summaries.
- **Limitations:** ROUGE does not measure semantic equivalence (valid paraphrases score lower), cannot detect subtle factual inversions, and penalizes valid summaries that draw from body sections rather than wording in the abstract. That is why we pair automated ROUGE with `evaluation/human_eval_rubric.md`.

---

## 14. How Retrieval Accuracy Is Measured

Implemented in `src/evaluation/metrics.py` & `runner.py`:
- **Precision@K:** Fraction of top-$K$ retrieved chunks belonging to `expected_documents`.
- **Recall@K:** Fraction of unique `expected_documents` appearing in top-$K$.
- **Hit Rate@K:** `1.0` if at least one expected document appears in top-$K$, else `0.0`.
- **MRR (Mean Reciprocal Rank):** Mean of $1 / \text{rank}$ of the first expected relevant document in top-$K$ (captures how high the first right answer sits).

---

## 15. How the Application Scales

- **Incremental SHA-256 Ingestion:** Unchanged documents are skipped in $O(\text{hash})$ without re-extracting or re-embedding.
- **SQLite Embedding Cache:** Re-indexing or query repeats hit the local cache instead of invoking the transformer model.
- **Future Scaling Path:** Swap `IndexFlatIP` for `IndexIVFFlat` or `IndexHNSWFlat` (or external Qdrant/pgvector) when chunks exceed ~100k; offload ingestion to an async worker queue (Celery/RQ); serve embeddings via ONNX/vLLM/TEI.

---

## 16. Technical Challenges and Solutions

1. **Preserving Page Citations Across Chunking:** Fixed by extracting PDFs page-by-page (`fitz`) and chunking within each page segment rather than concatenating the whole PDF before splitting.
2. **Incompatible BM25 vs Cosine Score Scales:** Solved with rank-based Reciprocal Rank Fusion (`1 / (60 + rank)`).
3. **Duplicate Ingestion & Slow Restarts:** Solved with SHA-256 file hashing in SQLite, disk persistence for FAISS + BM25, and an embedding cache.
4. **Offline / Keyless Local Testing:** Solved via `LLMProvider` abstraction (`OllamaProvider` with no API key + `OpenAIProvider` via env var) and deterministic test doubles (`DeterministicTestEmbedder`, `MockLLMProvider`) in `pytest`.

---

## 17. Project Limitations

- Scanned image-only PDFs without an embedded text layer require OCR (e.g., Tesseract) which is not enabled by default.
- `IndexFlatIP` performs exact linear vector scan (fast up to ~50k chunks, needs HNSW/IVF beyond that).
- Automated ROUGE depends on reference abstract wording and requires a live LLM (Ollama or OpenAI) for end-to-end LLM summary scoring.

---

## 18. Possible Improvements

- Add OCR fallback (`pytesseract` / Vision LLM) for scanned PDFs.
- Add semantic/parent-child (small-to-big) chunk retrieval so matching a small sentence retrieves the surrounding parent section.
- Add LLM-as-a-Judge faithfulness/groundedness metrics (RAGAS-style context precision & faithfulness) alongside ROUGE.
- Add streaming SSE responses for `/summarize` in FastAPI + Streamlit.

---

## Pitch Walkthroughs

### 2-Minute Project Explanation
> "I built an end-to-end Hybrid RAG Document Search and Summarization platform in Python using FastAPI, Streamlit, PyMuPDF, Sentence Transformers, FAISS, and BM25. Users can upload PDF, DOCX, TXT, CSV, or Markdown files, or ingest a public corpus of AI/IR research papers and technical articles. During ingestion, documents are cleaned, split into overlapping chunks while preserving document and page metadata, deduplicated via SHA-256 hashes, and persisted to SQLite, FAISS, and a BM25 index. At query time, the system supports Keyword (BM25), Semantic (FAISS), and Hybrid search fused with Reciprocal Rank Fusion—plus an optional Cross-Encoder reranker. Retrieved excerpts feed a grounded summarization pipeline supporting Short, Medium, and Detailed lengths with strict inline citations and abstention when evidence is missing, backed by a provider abstraction for both OpenAI and local Ollama. Finally, I built an automated evaluation suite measuring Precision@K, Recall@K, MRR, Hit Rate@K, and ROUGE-1/2/L with real CSV exports, charts, and pytest coverage."

### 5-Minute Technical Walkthrough
1. **Ingestion (`src/ingestion/`):** Format extractors (`extract_pdf` page-by-page with PyMuPDF, DOCX paragraphs+tables, CSV key-value rows, MD/TXT) $\rightarrow$ `clean_text` (NFKC, hyphen-linebreak repair, page-number removal) $\rightarrow$ `build_chunks` (recursive paragraph/sentence/word splitting with overlap and deterministic `chunk_id`) $\rightarrow$ `IngestionPipeline` (SHA-256 deduplication, SQLite metadata store, cached embeddings, persistent FAISS + BM25).
2. **Retrieval (`src/retrieval/`):** `KeywordRetriever` (BM25Okapi), `SemanticRetriever` (L2-normalized FAISS `IndexFlatIP`), `HybridRetriever` (RRF with $k=60$ and `chunk_id` deduplication), optional `CrossEncoderReranker`.
3. **Summarization (`src/llm/`, `src/summarization/`):** `LLMProvider` interface (`OpenAIProvider`, `OllamaProvider`), prompt templates enforcing strict grounding, length budgets (`short`, `medium`, `detailed`), `[N]` citations, and pre-LLM abstention on empty retrieval.
4. **API, UI & Evaluation (`src/api/`, `ui/`, `src/evaluation/`):** REST endpoints in FastAPI, 5-page Streamlit dashboard with search suggestions and pagination, automated evaluation generating real CSVs and Matplotlib comparison charts, plus unit/API `pytest` suite.

### 10-Minute Architecture Walkthrough
Walk through the system diagram layer by layer:
1. **Configuration & Container (`src/config.py`, `src/container.py`):** Pydantic-settings environment management, lazy singleton wiring, and dependency injection for testability.
2. **Storage Triad (`src/storage/`, `src/indexing/`):** Why three complementary stores are used (SQLite for relational metadata/text/hashes + embedding cache; FAISS for vector similarity; pickled BM25Okapi for lexical stats) and how `delete_document` / `rebuild_all_indexes` keep them synchronized.
3. **Retrieval Trade-offs:** Why RRF beats naive score averaging; why `min_semantic_score` prevents returning irrelevant garbage; when Cross-Encoder reranking helps.
4. **Grounding & Safety:** Why abstention happens *before* the LLM call when retrieval yields no hits, and how citation indices map back to `CitationItem` provenance.
5. **Evaluation Methodology:** Real corpus (`arXiv` + `Wikipedia`), query design, chunk-level Precision@K vs doc-level Recall@K/MRR, ROUGE limitations, and human evaluation rubric.

---

## 25 Likely Interview Questions & Answers

1. **Why did you use Hybrid Search instead of pure Semantic Search?**
   Pure semantic search struggles with exact acronyms, identifiers, and rare technical keywords (`BM25`, `k1`, `2005.11401`), while pure BM25 fails on synonyms and paraphrases. Combining both with RRF improves recall and ranking stability.
2. **How does Reciprocal Rank Fusion (RRF) work and why choose $k=60$?**
   RRF sums $1 / (k + \text{rank})$ across retrievers. Using rank instead of raw scores eliminates scale mismatch between BM25 and cosine similarity; $k=60$ is the standard constant from Cormack et al. (2009) that balances top ranks with cross-list consensus.
3. **Why did you choose `IndexFlatIP` in FAISS?**
   With L2-normalized embeddings, inner product equals cosine similarity. `IndexFlatIP` gives exact nearest-neighbor results with zero approximation error and sub-10ms latency for thousands of chunks. For 100k+ chunks, I would switch to `IndexHNSWFlat` or `IndexIVFFlat`.
4. **How do you preserve page numbers when chunking PDFs?**
   `extract_pdf` iterates page by page via PyMuPDF (`fitz`) and creates one `ExtractedSegment(text, page_number)` per page. `build_chunks` chunks within each segment so every `ChunkRecord` keeps the exact page number it came from.
5. **What happens if a user uploads the exact same file twice?**
   `IngestionPipeline` computes the file's SHA-256 hash and checks `MetadataStore.get_document_by_hash`. Matching indexed files are skipped (`status="skipped_duplicate"`) unless `force_reindex=True`.
6. **How do you avoid re-embedding unchanged text on re-indexing?**
   `EmbeddingService` maintains an `embedding_cache.sqlite` table keyed by `SHA-256(model_name + text)`. Only uncached texts are sent to `SentenceTransformer.encode`.
7. **How do you keep FAISS, BM25, and SQLite consistent when a document is deleted?**
   SQLite deletes the document and cascades to its chunks (`ON DELETE CASCADE`), then `IngestionPipeline.delete_document` rebuilds BM25 and FAISS from remaining active chunks (fast because embeddings are cached).
8. **How does your chunker avoid cutting words or sentences mid-thought?**
   `_split_segment_text` splits recursively by paragraphs (`\n\n`), then sentences (`[.!?]\s+`), then words, and aligns `chunk_overlap` to word boundaries.
9. **What is the difference between a Bi-Encoder and a Cross-Encoder?**
   A Bi-Encoder embeds query and document independently into vectors for fast ANN/cosine search. A Cross-Encoder feeds `[CLS] query [SEP] passage [SEP]` jointly through transformer self-attention, which is much slower but far more accurate for reranking top candidates.
10. **How does your system handle queries whose answers are not in the corpus?**
    First, `SemanticRetriever` and `KeywordRetriever` enforce relevance thresholds (`min_semantic_score`, `> 0.0` BM25) so unrelated chunks aren't returned. Second, if no chunks survive, `SummarizationService` skips the LLM and returns `evidence_found=False`. Third, if weak chunks survive, the system prompt forces the LLM to state when information is missing.
11. **How are Short, Medium, and Detailed summaries controlled?**
    `LENGTH_INSTRUCTIONS` in `src/summarization/prompts.py` pairs explicit structural/word-count instructions with tailored `max_tokens` budgets (`250`, `550`, `1100`).
12. **How did you abstract OpenAI and Ollama without requiring an API key for local models?**
    Both implement `LLMProvider` (`src/llm/base.py`). `OllamaProvider` talks to `OLLAMA_BASE_URL` (`http://localhost:11434`) via `ollama.Client` with no API key, while `OpenAIProvider` reads `OPENAI_API_KEY` from environment settings and fails cleanly with HTTP 503 if missing.
13. **Why use FastAPI + Streamlit instead of putting everything inside Streamlit?**
    Separating FastAPI (`src/api/`) from Streamlit (`ui/app.py`) decouples UI state from core retrieval/ingestion services, provides typed OpenAPI contracts, enables programmatic clients/tests (`TestClient`), and mirrors production microservice boundaries.
14. **How do you test the RAG system without spending OpenAI credits or downloading models in CI?**
    `tests/conftest.py` injects a `DeterministicTestEmbedder`, `FakeReranker`, and `MockLLMProvider` via `build_container(...)` and FastAPI `dependency_overrides[get_container]`, verifying real SQLite/FAISS/BM25/API execution deterministically offline.
15. **What is the difference between Precision@K, Recall@K, Hit Rate@K, and MRR?**
    Precision@K measures how many of the top-$K$ returned items are relevant; Recall@K measures how many total expected relevant documents were found in top-$K$; Hit Rate@K checks whether at least one relevant document appeared in top-$K$; MRR averages $1/\text{rank}$ of the first relevant result.
16. **Why is ROUGE insufficient on its own to evaluate RAG summaries?**
    ROUGE only checks surface n-gram overlap against a reference text. It penalizes valid paraphrases and cannot catch subtle factual hallucinations or wrong citations.
17. **What happens if a PDF has broken hyphenated words across line breaks?**
    `clean_text` applies `_HYPHEN_LINEBREAK_RE` (`r"(\w)-\s*\n\s*(\w)" -> r"\1\2"`) before chunking so words like `retriev-\nal` become `retrieval` and match BM25/embeddings properly.
18. **How does your BM25 tokenizer handle technical terms?**
    `tokenize_for_bm25` extracts `[a-zA-Z0-9]+(?:[-_.][a-zA-Z0-9]+)*` tokens lowercased, preserving identifiers like `gpt-4o-mini` or `v1.5` while filtering common English stopwords.
19. **How would you handle scanned PDFs in production?**
    Detect pages where `page.get_text("text")` yields minimal text despite embedded images, and route those pages through OCR (`pytesseract` or a multimodal VLM) before cleaning/chunking.
20. **How do you prevent returning random irrelevant chunks when `top_k=5`?**
    Both `KeywordRetriever` (`score > min_score`) and `SemanticRetriever` (`score >= min_score`) filter out results below threshold *after* retrieval, so `search` can return 0, 1, or 2 results instead of padding with noise.
21. **How does `Lost in the Middle` affect RAG prompt construction?**
    LLMs pay more attention to the beginning and end of long contexts. Keeping `top_k` focused (e.g., 5 chunks), sorting highest-relevance chunks first, and optionally using Cross-Encoder reranking keeps key evidence prominent.
22. **How do you handle CSV files in RAG?**
    `extract_csv` uses `csv.DictReader` to format each row as `"Row N | col1: val1 ; col2: val2"` so column headers stay attached to their values inside every chunk.
23. **How would you add multi-tenancy or document access control?**
    Add a `tenant_id` / `acl` column in SQLite `documents` & `chunks`, and apply pre-filtering (e.g., Qdrant/pgvector metadata filter or post-filter over an expanded FAISS candidate pool) before RRF and summarization.
24. **What are the latency bottlenecks in this pipeline?**
    On CPU, first-time model loading (~1-2s), batch embedding of large PDFs, optional Cross-Encoder reranking, and LLM generation latency (especially local Ollama). Model reuse (`_MODEL_REGISTRY`), embedding caching, and FAISS sub-10ms search keep query retrieval fast.
25. **If you had another week, what would you add next?**
    Streaming SSE tokens in `/summarize`, parent-document chunk expansion, RAGAS-style LLM-as-a-judge faithfulness scoring, and automated query rewriting (HyDE / multi-query expansion).
