"""Information Retrieval and ROUGE evaluation metric functions."""

from __future__ import annotations

from rouge_score import rouge_scorer


def precision_at_k(retrieved_doc_names: list[str], expected_docs: set[str], k: int) -> float:
    """Fraction of top-K retrieved chunks whose document belongs to expected_docs."""
    if k <= 0:
        return 0.0
    top_k = retrieved_doc_names[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc in top_k if doc in expected_docs)
    return hits / len(top_k)


def recall_at_k(retrieved_doc_names: list[str], expected_docs: set[str], k: int) -> float:
    """Fraction of unique expected documents retrieved within top-K results."""
    if not expected_docs or k <= 0:
        return 0.0
    top_k_unique = set(retrieved_doc_names[:k])
    hits = len(top_k_unique & expected_docs)
    return hits / len(expected_docs)


def hit_rate_at_k(retrieved_doc_names: list[str], expected_docs: set[str], k: int) -> float:
    """1.0 if at least one expected document appears in top-K, else 0.0."""
    if not expected_docs or k <= 0:
        return 0.0
    top_k_unique = set(retrieved_doc_names[:k])
    return 1.0 if (top_k_unique & expected_docs) else 0.0


def reciprocal_rank(retrieved_doc_names: list[str], expected_docs: set[str], k: int) -> float:
    """1 / rank of first expected document within top-K, else 0.0."""
    if not expected_docs or k <= 0:
        return 0.0
    for rank, doc in enumerate(retrieved_doc_names[:k], start=1):
        if doc in expected_docs:
            return 1.0 / rank
    return 0.0


def compute_rouge_scores(prediction: str, reference: str) -> dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 scores using rouge_score."""
    if not prediction.strip() or not reference.strip():
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return {
        "rouge1": round(scores["rouge1"].fmeasure, 4),
        "rouge2": round(scores["rouge2"].fmeasure, 4),
        "rougeL": round(scores["rougeL"].fmeasure, 4),
    }
