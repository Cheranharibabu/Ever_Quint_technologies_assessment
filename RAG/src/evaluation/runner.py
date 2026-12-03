"""End-to-end automated evaluation runner for retrieval and summarization."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.container import AppContainer
from src.evaluation.charts import generate_evaluation_charts
from src.evaluation.metrics import (
    compute_rouge_scores,
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.llm.base import LLMProviderError
from src.llm.factory import create_llm_provider
from src.models.schemas import RetrievalStrategy, SummarizeRequest, SummaryLength

logger = logging.getLogger("rag.evaluation")


def run_evaluation(
    container: AppContainer,
    dataset_path: Path,
    output_dir: Path,
    top_k: int = 5,
    evaluate_llm: bool = True,
    summary_lengths: tuple[SummaryLength, ...] = (SummaryLength.SHORT, SummaryLength.MEDIUM),
    llm_max_queries: int | None = None,
) -> dict[str, Any]:
    """Run real retrieval & ROUGE evaluation against indexed corpus and export CSVs + charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    test_cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not test_cases:
        raise ValueError(f"Test dataset at {dataset_path} is empty.")

    strategies = [
        RetrievalStrategy.KEYWORD,
        RetrievalStrategy.SEMANTIC,
        RetrievalStrategy.HYBRID,
    ]

    per_query_rows: list[dict[str, Any]] = []
    retrieval_summary: list[dict[str, Any]] = []

    for strategy in strategies:
        p_scores, r_scores, mrr_scores, hit_scores, latencies = [], [], [], [], []
        for case in test_cases:
            query = case["query"]
            expected = set(case["expected_documents"])
            resp = container.retrieval_service.search(
                query=query,
                strategy=strategy,
                top_k=top_k,
                min_score=0.0 if strategy == RetrievalStrategy.KEYWORD else None,
            )
            retrieved_docs = [item.document_name for item in resp.results]

            p = precision_at_k(retrieved_docs, expected, top_k)
            r = recall_at_k(retrieved_docs, expected, top_k)
            rr = reciprocal_rank(retrieved_docs, expected, top_k)
            hr = hit_rate_at_k(retrieved_docs, expected, top_k)

            p_scores.append(p)
            r_scores.append(r)
            mrr_scores.append(rr)
            hit_scores.append(hr)
            latencies.append(resp.elapsed_ms)

            per_query_rows.append(
                {
                    "query_id": case["id"],
                    "query": query,
                    "strategy": strategy.value,
                    "top_k": top_k,
                    "expected_documents": ";".join(sorted(expected)),
                    "retrieved_documents": ";".join(retrieved_docs),
                    "precision_at_k": round(p, 4),
                    "recall_at_k": round(r, 4),
                    "reciprocal_rank": round(rr, 4),
                    "hit_at_k": round(hr, 4),
                    "latency_ms": resp.elapsed_ms,
                }
            )

        n = len(test_cases)
        retrieval_summary.append(
            {
                "strategy": strategy.value,
                "top_k": top_k,
                "num_queries": n,
                "precision_at_k": round(sum(p_scores) / n, 4),
                "recall_at_k": round(sum(r_scores) / n, 4),
                "mrr": round(sum(mrr_scores) / n, 4),
                "hit_rate_at_k": round(sum(hit_scores) / n, 4),
                "avg_latency_ms": round(sum(latencies) / n, 2),
            }
        )

    # Summarization evaluation (ROUGE)
    summarization_rows: list[dict[str, Any]] = []
    summarization_summary: list[dict[str, Any]] = []
    llm_note = ""

    # 1. Always evaluate retrieved-context extractive baseline transparently for comparison
    ext_r1, ext_r2, ext_rl = [], [], []
    for case in test_cases:
        ref = case.get("reference_summary", "").strip()
        if not ref:
            continue
        hybrid_resp = container.retrieval_service.search(
            query=case["query"], strategy=RetrievalStrategy.HYBRID, top_k=top_k
        )
        extractive_text = " ".join(item.excerpt for item in hybrid_resp.results[:3])
        rouge = compute_rouge_scores(extractive_text, ref)
        ext_r1.append(rouge["rouge1"])
        ext_r2.append(rouge["rouge2"])
        ext_rl.append(rouge["rougeL"])
        summarization_rows.append(
            {
                "query_id": case["id"],
                "mode": "Extractive Top-3 Context",
                "provider": "none",
                "model": "hybrid-retrieval-top3",
                "rouge1": rouge["rouge1"],
                "rouge2": rouge["rouge2"],
                "rougeL": rouge["rougeL"],
                "generated_summary": extractive_text[:500],
            }
        )

    if ext_r1:
        summarization_summary.append(
            {
                "mode": "Extractive Top-3 Context",
                "num_queries": len(ext_r1),
                "rouge1": round(sum(ext_r1) / len(ext_r1), 4),
                "rouge2": round(sum(ext_r2) / len(ext_r2), 4),
                "rougeL": round(sum(ext_rl) / len(ext_rl), 4),
            }
        )

    # 2. Live LLM summarization evaluation when a provider is reachable
    if evaluate_llm:
        try:
            provider = create_llm_provider(container.settings)
            if provider.is_available():
                llm_cases = [c for c in test_cases if c.get("reference_summary", "").strip()]
                if llm_max_queries is not None and llm_max_queries > 0:
                    # Stratify across arXiv and Wikipedia categories when subsampling
                    arxiv_cases = [c for c in llm_cases if c.get("category") == "arxiv_research"]
                    wiki_cases = [c for c in llm_cases if c.get("category") != "arxiv_research"]
                    half = max(1, llm_max_queries // 2)
                    selected = arxiv_cases[:half] + wiki_cases[: llm_max_queries - half]
                    if len(selected) < llm_max_queries:
                        seen_ids = {c["id"] for c in selected}
                        selected.extend(c for c in llm_cases if c["id"] not in seen_ids)
                    llm_cases = selected[:llm_max_queries]

                for length in summary_lengths:
                    l_r1, l_r2, l_rl = [], [], []
                    for case in llm_cases:
                        ref = case.get("reference_summary", "").strip()
                        if not ref:
                            continue
                        sum_resp = container.summarization_service.summarize(
                            SummarizeRequest(
                                query=case["query"],
                                strategy=RetrievalStrategy.HYBRID,
                                top_k=top_k,
                                summary_length=length,
                            )
                        )
                        rouge = compute_rouge_scores(sum_resp.summary, ref)
                        l_r1.append(rouge["rouge1"])
                        l_r2.append(rouge["rouge2"])
                        l_rl.append(rouge["rougeL"])
                        summarization_rows.append(
                            {
                                "query_id": case["id"],
                                "mode": f"LLM ({length.value})",
                                "provider": sum_resp.provider_used,
                                "model": sum_resp.model_used,
                                "rouge1": rouge["rouge1"],
                                "rouge2": rouge["rouge2"],
                                "rougeL": rouge["rougeL"],
                                "generated_summary": sum_resp.summary,
                            }
                        )
                    if l_r1:
                        summarization_summary.append(
                            {
                                "mode": f"LLM ({length.value})",
                                "num_queries": len(l_r1),
                                "rouge1": round(sum(l_r1) / len(l_r1), 4),
                                "rouge2": round(sum(l_r2) / len(l_r2), 4),
                                "rougeL": round(sum(l_rl) / len(l_rl), 4),
                            }
                        )
            else:
                llm_note = (
                    f"Configured LLM provider '{provider.provider_name}' ({provider.model_name}) "
                    "was not reachable/configured during automated evaluation; ROUGE table shows "
                    "actual Hybrid Top-3 Extractive baseline only (no fabricated LLM scores)."
                )
        except LLMProviderError as exc:
            llm_note = f"LLM summarization skipped during evaluation: {exc}"
    else:
        llm_note = "LLM evaluation disabled for this run (--no-llm)."

    # Export CSVs
    pd.DataFrame(per_query_rows).to_csv(
        output_dir / "retrieval_per_query.csv", index=False
    )
    pd.DataFrame(retrieval_summary).to_csv(
        output_dir / "retrieval_summary.csv", index=False
    )
    if summarization_rows:
        pd.DataFrame(summarization_rows).to_csv(
            output_dir / "summarization_rouge_per_query.csv", index=False
        )
    if summarization_summary:
        pd.DataFrame(summarization_summary).to_csv(
            output_dir / "summarization_rouge_summary.csv", index=False
        )

    chart_paths = generate_evaluation_charts(
        retrieval_summary=retrieval_summary,
        summarization_summary=summarization_summary,
        output_dir=output_dir,
    )

    summary_payload = {
        "available": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "retrieval_metrics": retrieval_summary,
        "summarization_metrics": summarization_summary,
        "per_query_results": per_query_rows,
        "chart_paths": chart_paths,
        "notes": llm_note
        or "Automated retrieval and LLM ROUGE evaluation completed against the indexed corpus.",
    }
    (output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    return summary_payload
