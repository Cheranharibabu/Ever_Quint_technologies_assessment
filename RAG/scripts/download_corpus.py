"""Download a sizable, cleanly licensed multi-format public corpus for RAG ingestion & evaluation.

Sources:
1. arXiv Open-Access Research Papers (PDF) via export.arxiv.org & arxiv.org/pdf
   License: arXiv non-exclusive distribution / CC-BY where designated by authors.
2. Wikipedia Technical Articles (MD / TXT) via en.wikipedia.org/w/api.php
   License: CC BY-SA 4.0.
3. Generated structured catalog (CSV) and corpus guide (DOCX) summarizing downloaded sources.
"""

from __future__ import annotations

import csv
import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
from docx import Document as DocxDocument

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CORPUS_PDF_DIR = RAW_DIR / "arxiv_pdfs"
WIKI_DIR = RAW_DIR / "wikipedia"
MANIFEST_PATH = PROJECT_ROOT / "data" / "corpus_manifest.json"
EVAL_DATASET_PATH = PROJECT_ROOT / "evaluation" / "test_dataset.json"

ARXIV_PAPERS = [
    {
        "id": "2005.11401",
        "slug": "arxiv_2005_11401_rag_knowledge_intensive_nlp",
        "query": "How does Retrieval-Augmented Generation combine parametric and non-parametric memory for knowledge-intensive NLP tasks?",
    },
    {
        "id": "2004.04906",
        "slug": "arxiv_2004_04906_dense_passage_retrieval",
        "query": "How does Dense Passage Retrieval (DPR) train dual-encoder embeddings compared to BM25?",
    },
    {
        "id": "2112.04426",
        "slug": "arxiv_2112_04426_retro_retrieval_trillions_tokens",
        "query": "How does the RETRO autoregressive language model retrieve and condition on chunks from trillions of tokens?",
    },
    {
        "id": "2002.08909",
        "slug": "arxiv_2002_08909_realm_retrieval_augmented_pretraining",
        "query": "How does REALM backpropagate through a neural knowledge retriever during masked language model pre-training?",
    },
    {
        "id": "2004.12832",
        "slug": "arxiv_2004_12832_colbert_late_interaction",
        "query": "How does ColBERT use contextualized late interaction and MaxSim for efficient passage search?",
    },
    {
        "id": "2212.10496",
        "slug": "arxiv_2212_10496_hyde_zero_shot_dense_retrieval",
        "query": "How does Hypothetical Document Embeddings (HyDE) enable zero-shot dense retrieval without relevance labels?",
    },
    {
        "id": "2310.11511",
        "slug": "arxiv_2310_11511_self_rag_self_reflection",
        "query": "How does Self-RAG use reflection tokens to decide when to retrieve and critique generated output?",
    },
    {
        "id": "2401.15884",
        "slug": "arxiv_2401_15884_corrective_rag_crag",
        "query": "How does Corrective Retrieval Augmented Generation (CRAG) evaluate and refine retrieved documents?",
    },
    {
        "id": "2401.18059",
        "slug": "arxiv_2401_18059_raptor_tree_organized_retrieval",
        "query": "How does RAPTOR construct recursive summarization trees for multi-level document retrieval?",
    },
    {
        "id": "2307.03172",
        "slug": "arxiv_2307_03172_lost_in_the_middle",
        "query": "Why do large language models struggle to use relevant information placed in the middle of long input contexts?",
    },
    {
        "id": "1908.10084",
        "slug": "arxiv_1908_10084_sentence_bert",
        "query": "How does Sentence-BERT use siamese and triplet networks to compute semantically meaningful sentence embeddings?",
    },
    {
        "id": "1706.03762",
        "slug": "arxiv_1706_03762_attention_is_all_you_need",
        "query": "How does the Transformer architecture replace recurrence with scaled dot-product multi-head self-attention?",
    },
    {
        "id": "1810.04805",
        "slug": "arxiv_1810_04805_bert_bidirectional_transformers",
        "query": "How does BERT pre-train deep bidirectional representations using masked language modeling and next sentence prediction?",
    },
    {
        "id": "2210.03629",
        "slug": "arxiv_2210_03629_react_reasoning_and_acting",
        "query": "How does ReAct interleave chain-of-thought reasoning traces with external tool actions to reduce hallucination?",
    },
    {
        "id": "2201.11903",
        "slug": "arxiv_2201_11903_chain_of_thought_prompting",
        "query": "How does chain-of-thought prompting improve arithmetic, commonsense, and symbolic reasoning in large language models?",
    },
    {
        "id": "2106.09685",
        "slug": "arxiv_2106_09685_lora_low_rank_adaptation",
        "query": "How does LoRA reduce trainable parameters when fine-tuning large language models using low-rank matrix decomposition?",
    },
]

WIKIPEDIA_TOPICS = [
    ("Okapi BM25", "wiki_okapi_bm25.md", "What is the Okapi BM25 ranking function and how do k1 and b parameters control term frequency and length normalization?"),
    ("Information retrieval", "wiki_information_retrieval.md", "What are precision, recall, and ranking evaluation concepts in information retrieval?"),
    ("Cosine similarity", "wiki_cosine_similarity.txt", "How is cosine similarity defined mathematically for comparing document vectors?"),
    ("Vector database", "wiki_vector_database.md", "How do vector databases store and index high-dimensional embeddings for similarity search?"),
    ("Retrieval-augmented generation", "wiki_retrieval_augmented_generation.md", "What are the main architectural stages and benefits of retrieval-augmented generation?"),
    ("ROUGE (metric)", "wiki_rouge_metric.txt", "What are ROUGE-1, ROUGE-2, and ROUGE-L metrics and how do they evaluate summarization?"),
    ("Hallucination (artificial intelligence)", "wiki_ai_hallucination.md", "What causes hallucinations in large language models and what techniques mitigate them?"),
    ("Transformer (deep learning architecture)", "wiki_transformer_architecture.txt", "What are the core components of the Transformer neural network architecture?"),
]


def clean_xml_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def fetch_arxiv_metadata(client: httpx.Client, arxiv_ids: list[str]) -> dict[str, dict]:
    """Fetch paper title, authors, date, and verbatim abstract from arxiv.org/abs/<id>."""
    meta: dict[str, dict] = {}
    for aid in arxiv_ids:
        abs_url = f"https://arxiv.org/abs/{aid}"
        resp = client.get(abs_url, timeout=30.0)
        resp.raise_for_status()
        page = resp.text

        title_match = re.search(
            r'<meta name="citation_title" content="([^"]+)"', page
        )
        date_match = re.search(
            r'<meta name="citation_date" content="([^"]+)"', page
        )
        authors = re.findall(
            r'<meta name="citation_author" content="([^"]+)"', page
        )
        abs_match = re.search(
            r'<blockquote class="abstract[^"]*">\s*(?:<span[^>]*>Abstract:</span>)?(.*?)</blockquote>',
            page,
            re.DOTALL | re.IGNORECASE,
        )
        raw_abs = abs_match.group(1) if abs_match else ""
        clean_abs = clean_xml_text(html.unescape(re.sub(r"<[^>]+>", " ", raw_abs)))

        meta[aid] = {
            "arxiv_id": aid,
            "title": html.unescape(title_match.group(1)) if title_match else aid,
            "abstract": clean_abs,
            "published": date_match.group(1) if date_match else "",
            "authors": [html.unescape(a) for a in authors],
            "pdf_url": f"https://arxiv.org/pdf/{aid}.pdf",
            "abs_url": abs_url,
        }
        time.sleep(0.25)
    return meta


def fetch_wikipedia_article(client: httpx.Client, title: str) -> dict | None:
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": 1,
        "redirects": 1,
    }
    resp = client.get(
        "https://en.wikipedia.org/w/api.php",
        params=params,
        headers={"User-Agent": "HybridRAGInterviewProject/1.0 (educational-corpus-builder)"},
        timeout=30.0,
    )
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    for page_id, page_data in pages.items():
        if int(page_id) < 0:
            continue
        extract = (page_data.get("extract") or "").strip()
        if not extract:
            return None
        return {
            "title": page_data.get("title", title),
            "url": page_data.get("fullurl", f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"),
            "extract": extract,
        }
    return None


def main() -> None:
    CORPUS_PDF_DIR.mkdir(parents=True, exist_ok=True)
    WIKI_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict] = []
    eval_cases: list[dict] = []
    csv_rows: list[dict] = []

    headers = {"User-Agent": "HybridRAGCorpusDownloader/1.0 (research-evaluation)"}
    with httpx.Client(headers=headers, follow_redirects=True) as client:
        print("Fetching arXiv metadata...")
        arxiv_meta = fetch_arxiv_metadata(client, [p["id"] for p in ARXIV_PAPERS])

        for idx, paper in enumerate(ARXIV_PAPERS, start=1):
            aid = paper["id"]
            slug = paper["slug"]
            pdf_path = CORPUS_PDF_DIR / f"{slug}.pdf"
            meta = arxiv_meta.get(aid, {})
            pdf_url = meta.get("pdf_url", f"https://arxiv.org/pdf/{aid}.pdf")

            if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
                print(f"[{idx}/{len(ARXIV_PAPERS)}] Downloading {pdf_url} -> {pdf_path.name}")
                r = client.get(pdf_url, timeout=90.0)
                r.raise_for_status()
                pdf_path.write_bytes(r.content)
                time.sleep(0.5)
            else:
                print(f"[{idx}/{len(ARXIV_PAPERS)}] Cached {pdf_path.name}")

            manifest_entries.append(
                {
                    "document_name": slug,
                    "format": "pdf",
                    "source_type": "arXiv",
                    "license": "arXiv.org perpetual, non-exclusive license / Author CC-BY",
                    "url": meta.get("abs_url", f"https://arxiv.org/abs/{aid}"),
                    "title": meta.get("title", slug),
                    "local_path": str(pdf_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                }
            )
            csv_rows.append(
                {
                    "arxiv_id": aid,
                    "document_name": slug,
                    "title": meta.get("title", ""),
                    "authors": "; ".join(meta.get("authors", [])[:5]),
                    "published": meta.get("published", ""),
                    "url": meta.get("abs_url", ""),
                }
            )
            eval_cases.append(
                {
                    "id": f"Q{len(eval_cases) + 1:02d}",
                    "query": paper["query"],
                    "expected_documents": [slug],
                    "reference_summary": meta.get("abstract", ""),
                    "category": "arxiv_research",
                }
            )

        print("Fetching Wikipedia technical articles (CC BY-SA 4.0)...")
        for title, filename, query in WIKIPEDIA_TOPICS:
            article = fetch_wikipedia_article(client, title)
            if not article:
                print(f"Skipping missing Wikipedia topic: {title}")
                continue
            out_path = WIKI_DIR / filename
            header = f"# {article['title']}\nSource: {article['url']}\nLicense: CC BY-SA 4.0\n\n"
            out_path.write_text(header + article["extract"], encoding="utf-8")
            doc_stem = out_path.stem
            lead_para = article["extract"].split("\n\n")[0].strip()

            manifest_entries.append(
                {
                    "document_name": doc_stem,
                    "format": out_path.suffix.lstrip("."),
                    "source_type": "Wikipedia",
                    "license": "CC BY-SA 4.0",
                    "url": article["url"],
                    "title": article["title"],
                    "local_path": str(out_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                }
            )
            eval_cases.append(
                {
                    "id": f"Q{len(eval_cases) + 1:02d}",
                    "query": query,
                    "expected_documents": [doc_stem],
                    "reference_summary": lead_para,
                    "category": "wikipedia_reference",
                }
            )
            time.sleep(0.2)

    # Save structured CSV catalog (exercises CSV ingestion)
    catalog_csv_path = RAW_DIR / "arxiv_papers_catalog.csv"
    with catalog_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["arxiv_id", "document_name", "title", "authors", "published", "url"]
        )
        writer.writeheader()
        writer.writerows(csv_rows)

    manifest_entries.append(
        {
            "document_name": catalog_csv_path.stem,
            "format": "csv",
            "source_type": "Generated Catalog from arXiv API",
            "license": "CC0 / Metadata",
            "url": "https://export.arxiv.org/api/query",
            "title": "arXiv Corpus Catalog",
            "local_path": str(catalog_csv_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        }
    )

    # Save DOCX corpus overview (exercises DOCX ingestion)
    docx_path = RAW_DIR / "corpus_overview_guide.docx"
    doc = DocxDocument()
    doc.add_heading("Hybrid RAG Corpus Overview and Retrieval Evaluation Guide", level=1)
    doc.add_paragraph(
        "This corpus combines open-access foundational research papers from arXiv on "
        "Retrieval-Augmented Generation, Dense Passage Retrieval, ColBERT, HyDE, Self-RAG, "
        "CRAG, RAPTOR, Sentence-BERT, Transformers, ReAct, and LoRA with encyclopedic "
        "technical articles from Wikipedia covering Okapi BM25, vector databases, cosine similarity, "
        "hallucination mitigation, and ROUGE summarization metrics."
    )
    doc.add_heading("Included Research Papers", level=2)
    for row in csv_rows:
        doc.add_paragraph(
            f"{row['arxiv_id']}: {row['title']} — Authors: {row['authors']}",
            style="List Bullet",
        )
    doc.save(str(docx_path))

    manifest_entries.append(
        {
            "document_name": docx_path.stem,
            "format": "docx",
            "source_type": "Generated Corpus Guide",
            "license": "Project Documentation",
            "url": "",
            "title": "Hybrid RAG Corpus Overview Guide",
            "local_path": str(docx_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        }
    )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_documents": len(manifest_entries),
        "documents": manifest_entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    EVAL_DATASET_PATH.write_text(json.dumps(eval_cases, indent=2), encoding="utf-8")
    print(
        f"Done! Saved {len(manifest_entries)} corpus files and {len(eval_cases)} evaluation cases."
    )


if __name__ == "__main__":
    main()
