"""Matplotlib chart generation for retrieval and summarization evaluation results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_evaluation_charts(
    retrieval_summary: list[dict],
    summarization_summary: list[dict],
    output_dir: Path,
) -> list[str]:
    """Generate comparison PNG charts and return saved filenames."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    if retrieval_summary:
        strategies = [row["strategy"].title() for row in retrieval_summary]
        metrics = ["precision_at_k", "recall_at_k", "mrr", "hit_rate_at_k"]
        labels = ["Precision@K", "Recall@K", "MRR", "Hit Rate@K"]

        x = np.arange(len(labels))
        width = 0.25
        colors = ["#3b82f6", "#10b981", "#8b5cf6"]

        fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
        for idx, row in enumerate(retrieval_summary):
            vals = [row.get(m, 0.0) for m in metrics]
            offset = (idx - (len(retrieval_summary) - 1) / 2) * width
            bars = ax.bar(x + offset, vals, width, label=row["strategy"].title(), color=colors[idx % len(colors)])
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.2f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax.set_ylabel("Score (0.0 – 1.0)")
        ax.set_title("Retrieval Strategy Comparison (Keyword vs Semantic vs Hybrid RRF)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()

        chart1 = output_dir / "retrieval_comparison.png"
        fig.savefig(chart1)
        plt.close(fig)
        saved_files.append(chart1.name)

        # Latency chart
        fig2, ax2 = plt.subplots(figsize=(7, 4), dpi=150)
        latencies = [row.get("avg_latency_ms", 0.0) for row in retrieval_summary]
        bars2 = ax2.bar(strategies, latencies, color=colors[: len(strategies)], width=0.5)
        for bar in bars2:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f} ms",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax2.set_ylabel("Average Query Latency (ms)")
        ax2.set_title("Average Retrieval Latency by Strategy")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        fig2.tight_layout()

        chart2 = output_dir / "latency_comparison.png"
        fig2.savefig(chart2)
        plt.close(fig2)
        saved_files.append(chart2.name)

    if summarization_summary:
        fig3, ax3 = plt.subplots(figsize=(8, 4.5), dpi=150)
        modes = [row["mode"] for row in summarization_summary]
        rouge_keys = ["rouge1", "rouge2", "rougeL"]
        rouge_labels = ["ROUGE-1", "ROUGE-2", "ROUGE-L"]
        x = np.arange(len(rouge_labels))
        width = 0.25 if len(modes) > 1 else 0.4
        colors = ["#f59e0b", "#06b6d4", "#6366f1"]

        for idx, row in enumerate(summarization_summary):
            vals = [row.get(k, 0.0) for k in rouge_keys]
            offset = (idx - (len(modes) - 1) / 2) * width
            bars = ax3.bar(x + offset, vals, width, label=row["mode"], color=colors[idx % len(colors)])
            for bar in bars:
                h = bar.get_height()
                ax3.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        ax3.set_ylabel("F1 Score")
        ax3.set_title("Summarization Quality (ROUGE F1 Scores)")
        ax3.set_xticks(x)
        ax3.set_xticklabels(rouge_labels)
        ax3.set_ylim(0, min(1.0, max((row.get(k, 0.0) for row in summarization_summary for k in rouge_keys), default=0.5) + 0.18))
        ax3.grid(axis="y", linestyle="--", alpha=0.4)
        ax3.legend()
        fig3.tight_layout()

        chart3 = output_dir / "rouge_scores.png"
        fig3.savefig(chart3)
        plt.close(fig3)
        saved_files.append(chart3.name)

    return saved_files
