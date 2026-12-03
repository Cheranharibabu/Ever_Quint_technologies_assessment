"""Unit tests for BM25 keyword, FAISS semantic, Hybrid RRF, and reranking retrieval."""

from pathlib import Path

from src.models.schemas import RetrievalStrategy


def test_keyword_semantic_and_hybrid_retrieval(
    test_container, sample_files: dict[str, Path]
) -> None:
    test_container.ingestion_pipeline.ingest_files(list(sample_files.values()))

    # 1. Keyword search (BM25)
    kw = test_container.retrieval_service.search(
        query="Okapi BM25 term frequency saturation k1",
        strategy=RetrievalStrategy.KEYWORD,
        top_k=3,
    )
    assert kw.total_results >= 1
    assert kw.results[0].document_name == "bm25_notes"
    assert kw.results[0].keyword_score is not None

    # 2. Semantic search (FAISS)
    sem = test_container.retrieval_service.search(
        query="Reciprocal Rank Fusion dense cosine similarity",
        strategy=RetrievalStrategy.SEMANTIC,
        top_k=3,
    )
    assert sem.total_results >= 1
    assert any(r.document_name == "rag_architecture" for r in sem.results)
    assert sem.results[0].semantic_score is not None

    # 3. Hybrid RRF deduplicates chunks and fuses rankings
    hyb = test_container.retrieval_service.search(
        query="Reciprocal Rank Fusion BM25 cosine similarity",
        strategy=RetrievalStrategy.HYBRID,
        top_k=5,
    )
    assert hyb.total_results >= 1
    chunk_ids = [r.chunk_id for r in hyb.results]
    assert len(chunk_ids) == len(set(chunk_ids)), "Hybrid results must be deduplicated"
    assert hyb.results[0].document_name == "rag_architecture"
    assert hyb.results[0].page_number == 2


def test_unrelated_query_returns_empty_not_random_chunks(
    test_container, sample_files: dict[str, Path]
) -> None:
    test_container.ingestion_pipeline.ingest_files(list(sample_files.values()))

    res = test_container.retrieval_service.search(
        query="xylophone photosynthesis quantum submarine recipe",
        strategy=RetrievalStrategy.HYBRID,
        top_k=5,
        min_score=0.5,
    )
    assert res.total_results == 0
    assert res.results == []


def test_reranker_reorders_results(test_container, sample_files: dict[str, Path]) -> None:
    test_container.ingestion_pipeline.ingest_files(list(sample_files.values()))
    res = test_container.retrieval_service.search(
        query="ROUGE-1 ROUGE-2 Precision@K MRR",
        strategy=RetrievalStrategy.HYBRID,
        top_k=3,
        use_reranker=True,
    )
    assert res.total_results >= 1
    assert res.results[0].document_name == "evaluation_guide"
    assert res.results[0].rerank_score is not None
