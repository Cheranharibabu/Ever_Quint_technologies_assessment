"""Dependency container wiring persistent stores, retrieval, summarization, and ingestion."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from src.config import Settings, get_settings
from src.indexing.bm25_store import BM25Store
from src.indexing.embeddings import Embedder, EmbeddingService
from src.indexing.vector_store import FaissVectorStore
from src.ingestion.pipeline import IngestionPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.keyword_retriever import KeywordRetriever
from src.retrieval.reranker import CrossEncoderReranker, Reranker
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.service import RetrievalService
from src.storage.metadata_store import MetadataStore
from src.summarization.summarizer import SummarizationService


@dataclass
class AppContainer:
    """Holds initialized singleton service instances for API, CLI, and Streamlit."""

    settings: Settings
    metadata_store: MetadataStore
    vector_store: FaissVectorStore
    bm25_store: BM25Store
    embedder: Embedder
    ingestion_pipeline: IngestionPipeline
    retrieval_service: RetrievalService
    summarization_service: SummarizationService


def build_container(
    settings: Settings | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
) -> AppContainer:
    """Construct a wired AppContainer (supports test doubles for embedder/reranker)."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    metadata_store = MetadataStore(cfg.db_path)
    vector_store = FaissVectorStore(cfg.faiss_index_path)
    bm25_store = BM25Store(cfg.bm25_index_path)

    active_embedder = embedder or EmbeddingService(
        model_name=cfg.embedding_model,
        cache_path=cfg.embedding_cache_path,
        batch_size=cfg.embedding_batch_size,
    )
    active_reranker = reranker if reranker is not None else CrossEncoderReranker(cfg.reranker_model)

    ingestion_pipeline = IngestionPipeline(
        settings=cfg,
        metadata_store=metadata_store,
        vector_store=vector_store,
        bm25_store=bm25_store,
        embedder=active_embedder,
    )

    keyword_retriever = KeywordRetriever(bm25_store=bm25_store, metadata_store=metadata_store)
    semantic_retriever = SemanticRetriever(
        embedder=active_embedder,
        vector_store=vector_store,
        metadata_store=metadata_store,
    )
    hybrid_retriever = HybridRetriever(
        keyword_retriever=keyword_retriever,
        semantic_retriever=semantic_retriever,
        rrf_k=cfg.rrf_k,
    )
    retrieval_service = RetrievalService(
        settings=cfg,
        keyword_retriever=keyword_retriever,
        semantic_retriever=semantic_retriever,
        hybrid_retriever=hybrid_retriever,
        metadata_store=metadata_store,
        reranker=active_reranker,
    )
    summarization_service = SummarizationService(
        settings=cfg,
        retrieval_service=retrieval_service,
    )

    return AppContainer(
        settings=cfg,
        metadata_store=metadata_store,
        vector_store=vector_store,
        bm25_store=bm25_store,
        embedder=active_embedder,
        ingestion_pipeline=ingestion_pipeline,
        retrieval_service=retrieval_service,
        summarization_service=summarization_service,
    )


@lru_cache(maxsize=1)
def get_container() -> AppContainer:
    """Return cached singleton AppContainer for the active process."""
    return build_container()
