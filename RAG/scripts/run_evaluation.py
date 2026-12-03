"""CLI script to run automated retrieval and ROUGE summarization evaluations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.container import get_container
from src.evaluation.runner import run_evaluation
from src.logging_config import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hybrid RAG evaluation pipeline.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "test_dataset.json",
        help="Path to test_dataset.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "evaluation" / "results",
        help="Directory for evaluation CSVs, JSON summary, and charts.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-K cutoff for retrieval metrics.")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip live LLM summarization evaluation (runs retrieval + extractive ROUGE baseline).",
    )
    parser.add_argument(
        "--llm-max-queries",
        type=int,
        default=8,
        help="Maximum stratified queries to evaluate with the live LLM (0 = all queries).",
    )
    args = parser.parse_args()

    configure_logging()
    container = get_container()
    stats = container.metadata_store.get_stats()
    if stats["total_chunks"] == 0:
        print("Error: No indexed chunks found. Run `python scripts/ingest_corpus.py` first.")
        sys.exit(1)

    summary = run_evaluation(
        container=container,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        top_k=args.top_k,
        evaluate_llm=not args.no_llm,
        llm_max_queries=args.llm_max_queries if args.llm_max_queries > 0 else None,
    )

    print("\n=== Retrieval Evaluation Summary ===")
    for row in summary["retrieval_metrics"]:
        print(
            f"  {row['strategy']:8s} | P@{row['top_k']}={row['precision_at_k']:.4f} | "
            f"R@{row['top_k']}={row['recall_at_k']:.4f} | MRR={row['mrr']:.4f} | "
            f"Hit@{row['top_k']}={row['hit_rate_at_k']:.4f} | "
            f"Latency={row['avg_latency_ms']:.2f} ms"
        )

    print("\n=== Summarization ROUGE Summary ===")
    for row in summary["summarization_metrics"]:
        print(
            f"  {row['mode']:26s} | ROUGE-1={row['rouge1']:.4f} | "
            f"ROUGE-2={row['rouge2']:.4f} | ROUGE-L={row['rougeL']:.4f}"
        )

    print(f"\nCharts generated: {summary['chart_paths']}")
    print(f"Notes: {summary['notes']}")


if __name__ == "__main__":
    main()
