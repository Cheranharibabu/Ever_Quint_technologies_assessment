"""Unit tests for IR retrieval metrics and ROUGE evaluation calculations."""

from src.evaluation.metrics import (
    compute_rouge_scores,
    hit_rate_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_retrieval_metrics() -> None:
    retrieved = ["doc_b", "doc_a", "doc_c", "doc_a", "doc_d"]
    expected = {"doc_a", "doc_d"}

    # 3 out of 5 chunks come from expected docs (doc_a x2, doc_d x1)
    assert precision_at_k(retrieved, expected, 5) == 0.6
    # Both expected docs found in top 5
    assert recall_at_k(retrieved, expected, 5) == 1.0
    # Only doc_a found in top 3
    assert recall_at_k(retrieved, expected, 3) == 0.5
    assert hit_rate_at_k(retrieved, expected, 5) == 1.0
    assert hit_rate_at_k(retrieved, {"doc_z"}, 5) == 0.0
    # First expected doc is at rank 2 -> MRR = 0.5
    assert reciprocal_rank(retrieved, expected, 5) == 0.5
    assert reciprocal_rank(retrieved, {"doc_z"}, 5) == 0.0


def test_rouge_scores() -> None:
    ref = "Retrieval-augmented generation combines neural language models with external vector search."
    pred = "Retrieval-augmented generation pairs language models with external vector search."
    scores = compute_rouge_scores(pred, ref)
    assert scores["rouge1"] > 0.7
    assert scores["rougeL"] > 0.7
    assert compute_rouge_scores("", ref)["rouge1"] == 0.0
