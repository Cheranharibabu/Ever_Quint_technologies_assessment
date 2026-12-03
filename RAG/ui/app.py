"""Streamlit UI for the AI-Powered Hybrid RAG Document Search & Summarization System."""

from __future__ import annotations

import math
import os
from pathlib import Path

import httpx
import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
PROJECT_ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="Hybrid RAG Search & Summarization",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


def api_get(path: str, timeout: float = 30.0):
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        resp = client.get(path)
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, json_payload: dict, timeout: float = 120.0):
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        resp = client.post(path, json=json_payload)
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.content else resp.text
            raise RuntimeError(f"API error ({resp.status_code}): {detail}")
        return resp.json()


def api_delete(path: str, timeout: float = 30.0):
    with httpx.Client(base_url=API_BASE_URL, timeout=timeout) as client:
        resp = client.delete(path)
        resp.raise_for_status()
        return resp.json()


def api_upload(files, force_reindex: bool, chunk_size: int, chunk_overlap: int):
    multipart = [
        ("files", (f.name, f.getvalue(), f.type or "application/octet-stream"))
        for f in files
    ]
    params = {
        "force_reindex": str(force_reindex).lower(),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
    }
    with httpx.Client(base_url=API_BASE_URL, timeout=300.0) as client:
        resp = client.post("/documents/upload", files=multipart, params=params)
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.content else resp.text
            raise RuntimeError(f"Upload failed ({resp.status_code}): {detail}")
        return resp.json()


# Sidebar navigation & backend health
st.sidebar.title("Hybrid RAG System")
st.sidebar.caption("BM25 + FAISS Semantic Search + RRF + LLM Summarization")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Document Management",
        "Document Search",
        "AI Summarization",
        "Evaluation Dashboard",
    ],
)

health_data = None
backend_error = None
try:
    health_data = api_get("/health", timeout=5.0)
except Exception as exc:
    backend_error = str(exc)

st.sidebar.divider()
if health_data:
    st.sidebar.success("FastAPI Backend: Connected")
    st.sidebar.metric("Indexed Documents", health_data["indexed_documents"])
    st.sidebar.metric("Total Chunks", health_data["total_chunks"])
    st.sidebar.caption(
        f"Default LLM: `{health_data['default_llm_provider']}` "
        f"(`{health_data['default_llm_model']}`)"
    )
    gemini_badge = "Configured" if health_data.get("gemini_configured") else "No API Key"
    ollama_badge = "Online" if health_data["ollama_reachable"] else "Offline"
    openai_badge = "Configured" if health_data["openai_configured"] else "No API Key"
    st.sidebar.caption(f"Gemini: {gemini_badge} | Ollama: {ollama_badge} | OpenAI: {openai_badge}")
else:
    st.sidebar.error("FastAPI Backend: Offline")
    st.sidebar.code("uvicorn src.api.main:app --reload", language="bash")
    st.error(
        f"Cannot reach FastAPI backend at `{API_BASE_URL}`. "
        f"Start the API server first (`uvicorn src.api.main:app --port 8000`).\n\nDetails: {backend_error}"
    )
    st.stop()


# ============================================================
# 1. DASHBOARD
# ============================================================
if page == "Dashboard":
    st.title("AI-Powered Document Search & Summarization System")
    st.markdown(
        "End-to-end Retrieval-Augmented Generation (RAG) platform combining **BM25 keyword matching**, "
        "**FAISS dense vector search**, **Reciprocal Rank Fusion (RRF)**, optional **Cross-Encoder reranking**, "
        "and **grounded LLM summarization** with page-level citations."
    )

    stats = api_get("/stats")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed Documents", stats["indexed_documents"])
    c2.metric("Total Chunks", stats["total_chunks"])
    c3.metric("LLM Provider", stats["llm_provider"].upper())
    c4.metric("Failed Documents", stats["failed_documents"])

    st.divider()
    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Active Configuration")
        st.markdown(
            f"- **Embedding Model:** `{stats['embedding_model']}`\n"
            f"- **Default LLM:** `{stats['llm_provider']}` (`{stats['llm_model']}`)\n"
            f"- **Storage Path:** `{stats['storage_dir']}`\n"
            f"- **Last Ingested:** `{stats['last_ingested_at'] or 'None yet'}`"
        )
    with col_right:
        st.subheader("Indexing Status & Capabilities")
        status_label = (
            "Ready for Search & Summarization"
            if stats["total_chunks"] > 0
            else "Empty Index — Upload or Ingest Corpus"
        )
        st.info(f"**Index Status:** {status_label}")
        st.markdown(
            "- Supported formats: `PDF`, `DOCX`, `TXT`, `CSV`, `MD`\n"
            "- Retrieval strategies: `Keyword (BM25)`, `Semantic (FAISS)`, `Hybrid (RRF)`\n"
            "- Summary lengths: `Short`, `Medium`, `Detailed` with strict citation grounding"
        )


# ============================================================
# 2. DOCUMENT MANAGEMENT
# ============================================================
elif page == "Document Management":
    st.title("Document Management & Ingestion")

    with st.expander("Upload New Documents", expanded=True):
        uploaded_files = st.file_uploader(
            "Select PDF, DOCX, TXT, CSV, or MD files",
            type=["pdf", "docx", "txt", "csv", "md"],
            accept_multiple_files=True,
        )
        u1, u2, u3 = st.columns(3)
        chunk_size = u1.number_input("Chunk Size (chars)", min_value=200, max_value=4000, value=800, step=50)
        chunk_overlap = u2.number_input("Chunk Overlap (chars)", min_value=0, max_value=1000, value=150, step=25)
        force_reindex = u3.checkbox("Force re-index duplicates", value=False)

        if st.button("Ingest Uploaded Files", type="primary", disabled=not uploaded_files):
            with st.spinner("Extracting, cleaning, chunking, embedding, and indexing..."):
                try:
                    result = api_upload(uploaded_files, force_reindex, int(chunk_size), int(chunk_overlap))
                    st.success(
                        f"Processed {result['total_files']} file(s) in {result['elapsed_ms']:.1f} ms | "
                        f"Indexed: {result['indexed_count']}, Skipped duplicates: {result['skipped_count']}, "
                        f"Failed: {result['failed_count']} | Chunks added: {result['total_chunks_added']}"
                    )
                    st.dataframe(pd.DataFrame(result["items"]), use_container_width=True)
                except Exception as exc:
                    st.error(str(exc))

    st.divider()
    col_hdr, col_btn1, col_btn2 = st.columns([4, 1.5, 1.5])
    col_hdr.subheader("Indexed Corpus & Uploaded Documents")
    if col_btn1.button("Ingest `data/raw`"):
        with st.spinner("Scanning and ingesting data/raw directory..."):
            try:
                res = api_post("/documents/ingest", {"force_reindex": False}, timeout=300.0)
                st.success(
                    f"Indexed {res['indexed_count']} new file(s), skipped {res['skipped_count']} duplicate(s), "
                    f"added {res['total_chunks_added']} chunks."
                )
            except Exception as exc:
                st.error(str(exc))
    if col_btn2.button("Rebuild Indexes"):
        with st.spinner("Rebuilding BM25 and FAISS indexes..."):
            try:
                res = api_post("/documents/reindex", {}, timeout=300.0)
                st.success(f"Rebuilt indexes across {res['total_chunks']} chunks.")
            except Exception as exc:
                st.error(str(exc))

    docs = api_get("/documents")
    if not docs:
        st.warning("No documents are currently registered. Upload files or run corpus ingestion.")
    else:
        df_docs = pd.DataFrame(docs)
        display_cols = [
            "document_id",
            "document_name",
            "file_type",
            "page_count",
            "chunk_count",
            "status",
            "error_message",
            "ingested_at",
        ]
        st.dataframe(df_docs[display_cols], use_container_width=True)

        st.subheader("Remove a Document")
        doc_map = {f"{d['document_name']} ({d['document_id']}) [{d['status']}]": d["document_id"] for d in docs}
        selected_label = st.selectbox("Select document to delete", list(doc_map.keys()))
        if st.button("Delete Selected Document", type="secondary"):
            try:
                api_delete(f"/documents/{doc_map[selected_label]}")
                st.success("Document removed and indexes updated.")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


# ============================================================
# 3. DOCUMENT SEARCH
# ============================================================
elif page == "Document Search":
    st.title("Hybrid Document Search")

    if "search_query_input" not in st.session_state:
        st.session_state["search_query_input"] = ""
    if "search_page" not in st.session_state:
        st.session_state["search_page"] = 1

    suggestions = api_get("/search/suggestions")
    if suggestions:
        st.caption("Suggested Queries:")
        sug_cols = st.columns(min(4, len(suggestions)))
        for idx, sug in enumerate(suggestions[:4]):
            if sug_cols[idx].button(sug[:52] + ("..." if len(sug) > 52 else ""), key=f"sug_{idx}"):
                st.session_state["search_query_input"] = sug
                st.session_state["search_page"] = 1

    query = st.text_input(
        "Enter natural-language query",
        key="search_query_input",
        placeholder="e.g., How does Reciprocal Rank Fusion combine BM25 and dense retrieval?",
    )

    c1, c2, c3, c4 = st.columns(4)
    strategy = c1.selectbox("Retrieval Strategy", ["hybrid", "semantic", "keyword"])
    top_k = c2.slider("Top K Results", min_value=1, max_value=30, value=10)
    page_size = c3.selectbox("Results per Page", [3, 5, 10], index=1)
    use_reranker = c4.checkbox("Cross-Encoder Reranker", value=False)

    compare_all = st.checkbox("Compare Keyword vs Semantic vs Hybrid side-by-side", value=False)

    if st.button("Search", type="primary"):
        if not query.strip():
            st.warning("Please enter a search query.")
        else:
            st.session_state["search_page"] = 1
            with st.spinner("Searching corpus..."):
                if compare_all:
                    st.session_state["compare_results"] = {
                        strat: api_post(
                            "/search",
                            {
                                "query": query,
                                "strategy": strat,
                                "top_k": top_k,
                                "use_reranker": use_reranker,
                            },
                        )
                        for strat in ("keyword", "semantic", "hybrid")
                    }
                    st.session_state.pop("last_search_response", None)
                else:
                    st.session_state["last_search_response"] = api_post(
                        "/search",
                        {
                            "query": query,
                            "strategy": strategy,
                            "top_k": top_k,
                            "use_reranker": use_reranker,
                        },
                    )
                    st.session_state.pop("compare_results", None)

    if "compare_results" in st.session_state:
        comp = st.session_state["compare_results"]
        cols = st.columns(3)
        for col, strat in zip(cols, ("keyword", "semantic", "hybrid")):
            res = comp[strat]
            with col:
                st.subheader(f"{strat.title()} ({res['total_results']} hits, {res['elapsed_ms']} ms)")
                for idx, item in enumerate(res["results"][:5], start=1):
                    page_txt = f"Page {item['page_number']}" if item["page_number"] else "Page N/A"
                    with st.container(border=True):
                        st.markdown(f"**#{idx} {item['document_name']}** ({page_txt})")
                        st.caption(f"Score: `{item['score']:.4f}` | `{item['source_file']}`")
                        st.write(item["excerpt"][:350] + ("..." if len(item["excerpt"]) > 350 else ""))

    elif "last_search_response" in st.session_state:
        resp = st.session_state["last_search_response"]
        results = resp["results"]
        st.caption(
            f"Strategy: **{resp['strategy'].upper()}** | Returned **{resp['total_results']}** "
            f"result(s) in **{resp['elapsed_ms']} ms**"
        )
        if not results:
            st.info("No relevant chunks met the retrieval threshold for this query.")
        else:
            total_pages = max(1, math.ceil(len(results) / page_size))
            curr_page = min(st.session_state["search_page"], total_pages)
            start = (curr_page - 1) * page_size
            end = start + page_size

            for rank, item in enumerate(results[start:end], start=start + 1):
                page_txt = f"Page {item['page_number']}" if item["page_number"] else "Page N/A"
                with st.container(border=True):
                    h1, h2 = st.columns([4, 1])
                    h1.markdown(f"### #{rank} {item['document_name']} ({page_txt})")
                    h2.metric("Score", f"{item['score']:.4f}")
                    meta_parts = [f"File: `{item['source_file']}`", f"Strategy: `{item['strategy']}`"]
                    if item.get("keyword_score") is not None:
                        meta_parts.append(f"BM25: `{item['keyword_score']:.3f}`")
                    if item.get("semantic_score") is not None:
                        meta_parts.append(f"Cosine: `{item['semantic_score']:.3f}`")
                    if item.get("rerank_score") is not None:
                        meta_parts.append(f"Rerank: `{item['rerank_score']:.3f}`")
                    st.caption(" | ".join(meta_parts))
                    st.write(item["excerpt"])

            if total_pages > 1:
                p_prev, p_info, p_next = st.columns([1, 2, 1])
                if p_prev.button("Previous Page", disabled=curr_page <= 1):
                    st.session_state["search_page"] = curr_page - 1
                    st.rerun()
                p_info.markdown(
                    f"<div style='text-align:center; padding-top:8px;'>Page {curr_page} of {total_pages}</div>",
                    unsafe_allow_html=True,
                )
                if p_next.button("Next Page", disabled=curr_page >= total_pages):
                    st.session_state["search_page"] = curr_page + 1
                    st.rerun()


# ============================================================
# 4. AI SUMMARIZATION
# ============================================================
elif page == "AI Summarization":
    st.title("Grounded AI Summarization")

    default_q = st.session_state.get("search_query_input", "")
    sum_query = st.text_area(
        "Question or topic to summarize from the corpus",
        value=default_q,
        placeholder="e.g., Summarize the methods and findings of Retrieval-Augmented Generation for knowledge-intensive NLP tasks.",
        height=90,
    )

    s1, s2, s3, s4 = st.columns(4)
    sum_length = s1.selectbox("Summary Length", ["short", "medium", "detailed"], index=1)
    sum_strategy = s2.selectbox("Retrieval Strategy", ["hybrid", "semantic", "keyword"], index=0)
    sum_top_k = s3.slider("Evidence Chunks (Top K)", min_value=2, max_value=15, value=5)
    provider_choice = s4.selectbox(
        "LLM Provider",
        ["default", "gemini", "ollama", "openai"],
        index=0,
    )
    model_override = st.text_input(
        "Optional Model Override (leave blank for configured default)",
        value="",
        placeholder="e.g., gemini-2.5-flash, qwen2.5:3b, or gpt-4o-mini",
    )

    if st.button("Generate Grounded Summary", type="primary"):
        if not sum_query.strip():
            st.warning("Please enter a query.")
        else:
            payload = {
                "query": sum_query,
                "strategy": sum_strategy,
                "top_k": sum_top_k,
                "summary_length": sum_length,
            }
            if provider_choice != "default":
                payload["provider"] = provider_choice
            if model_override.strip():
                payload["model"] = model_override.strip()

            with st.spinner("Retrieving evidence and generating grounded summary..."):
                try:
                    res = api_post("/summarize", payload, timeout=180.0)
                    st.session_state["last_summary_response"] = res
                except Exception as exc:
                    st.error(str(exc))

    if "last_summary_response" in st.session_state:
        res = st.session_state["last_summary_response"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Provider", res["provider_used"].upper())
        m2.metric("Model", res["model_used"])
        m3.metric("Retrieval Time", f"{res['retrieval_elapsed_ms']} ms")
        m4.metric("Generation Time", f"{res['generation_elapsed_ms']} ms")

        if not res["evidence_found"]:
            st.warning(res["summary"])
        else:
            st.subheader(f"Generated Summary ({res['summary_length'].title()})")
            st.markdown(res["summary"])

            st.subheader("Source Citations")
            for cit in res["citations"]:
                page_txt = f"Page {cit['page_number']}" if cit["page_number"] else "Page N/A"
                with st.expander(
                    f"[{cit['citation_index']}] {cit['document_name']} ({page_txt}) — Score: {cit['score']:.4f}"
                ):
                    st.caption(f"Source File: `{cit['source_file']}` | Chunk ID: `{cit['chunk_id']}`")
                    st.write(cit["excerpt"])


# ============================================================
# 5. EVALUATION DASHBOARD
# ============================================================
elif page == "Evaluation Dashboard":
    st.title("Evaluation & Benchmark Dashboard")

    eval_data = api_get("/evaluation/results")
    if not eval_data.get("available"):
        st.warning(eval_data.get("notes", "No evaluation results found yet."))
        st.code("python scripts/run_evaluation.py", language="bash")
    else:
        st.caption(f"Last evaluated: `{eval_data.get('generated_at')}`")
        if eval_data.get("notes"):
            st.info(eval_data["notes"])

        st.subheader("Retrieval Metrics Comparison")
        if eval_data["retrieval_metrics"]:
            df_ret = pd.DataFrame(eval_data["retrieval_metrics"])
            st.dataframe(df_ret, use_container_width=True)

        st.subheader("Summarization Quality (ROUGE Scores)")
        if eval_data["summarization_metrics"]:
            df_sum = pd.DataFrame(eval_data["summarization_metrics"])
            st.dataframe(df_sum, use_container_width=True)

        charts = eval_data.get("chart_paths", [])
        if charts:
            st.subheader("Comparison Charts")
            chart_cols = st.columns(min(2, len(charts)))
            for idx, chart_name in enumerate(charts):
                local_chart = PROJECT_ROOT / "evaluation" / "results" / chart_name
                if local_chart.exists():
                    chart_cols[idx % len(chart_cols)].image(
                        str(local_chart), caption=chart_name, use_container_width=True
                    )

        with st.expander("Per-Query Evaluation Breakdown"):
            if eval_data["per_query_results"]:
                st.dataframe(pd.DataFrame(eval_data["per_query_results"]), use_container_width=True)

        rubric_path = PROJECT_ROOT / "evaluation" / "human_eval_rubric.md"
        if rubric_path.exists():
            with st.expander("Human Evaluation Guidelines & Rubric"):
                st.markdown(rubric_path.read_text(encoding="utf-8"))
