"""Pydantic schemas shared across ingestion, retrieval, summarization, evaluation, and API."""

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class RetrievalStrategy(str, Enum):
    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


class SummaryLength(str, Enum):
    SHORT = "short"
    MEDIUM = "medium"
    DETAILED = "detailed"


class LLMProviderName(str, Enum):
    OLLAMA = "ollama"
    OPENAI = "openai"
    GEMINI = "gemini"


class DocumentRecord(BaseModel):
    document_id: str
    document_name: str
    source_file: str
    file_type: str
    file_hash: str
    file_size_bytes: int
    page_count: Optional[int] = None
    chunk_count: int = 0
    status: str = "indexed"
    error_message: Optional[str] = None
    ingested_at: datetime


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    source_file: str
    page_number: Optional[int] = None
    chunk_index: int
    chunk_text: str
    char_count: int


class IngestionItemResult(BaseModel):
    file_name: str
    document_id: Optional[str] = None
    status: Literal["indexed", "skipped_duplicate", "failed"]
    chunks_created: int = 0
    page_count: Optional[int] = None
    elapsed_ms: float = 0.0
    message: str = ""


class IngestionResponse(BaseModel):
    total_files: int
    indexed_count: int
    skipped_count: int
    failed_count: int
    total_chunks_added: int
    elapsed_ms: float
    items: list[IngestionItemResult]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    top_k: int = Field(default=5, ge=1, le=50)
    min_score: Optional[float] = Field(default=None)
    use_reranker: bool = False


class SearchResultItem(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    source_file: str
    page_number: Optional[int] = None
    excerpt: str
    score: float
    strategy: RetrievalStrategy
    keyword_score: Optional[float] = None
    semantic_score: Optional[float] = None
    rerank_score: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    strategy: RetrievalStrategy
    top_k: int
    total_results: int
    elapsed_ms: float
    results: list[SearchResultItem]


class SummarizeRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    strategy: RetrievalStrategy = RetrievalStrategy.HYBRID
    top_k: int = Field(default=5, ge=1, le=25)
    summary_length: SummaryLength = SummaryLength.MEDIUM
    provider: Optional[LLMProviderName] = None
    model: Optional[str] = None
    use_reranker: bool = False
    min_score: Optional[float] = None


class CitationItem(BaseModel):
    citation_index: int
    document_id: str
    document_name: str
    source_file: str
    page_number: Optional[int] = None
    chunk_id: str
    excerpt: str
    score: float


class SummarizeResponse(BaseModel):
    query: str
    summary_length: SummaryLength
    provider_used: str
    model_used: str
    strategy: RetrievalStrategy
    summary: str
    grounded: bool
    evidence_found: bool
    citations: list[CitationItem]
    retrieval_elapsed_ms: float
    generation_elapsed_ms: float
    total_elapsed_ms: float


class HealthResponse(BaseModel):
    status: str
    indexed_documents: int
    total_chunks: int
    default_llm_provider: str
    default_llm_model: str
    embedding_model: str
    reranker_enabled: bool
    ollama_reachable: bool
    openai_configured: bool
    gemini_configured: bool = False


class SystemStatsResponse(BaseModel):
    indexed_documents: int
    failed_documents: int
    total_chunks: int
    storage_dir: str
    last_ingested_at: Optional[datetime] = None
    embedding_model: str
    llm_provider: str
    llm_model: str


class EvaluationSummaryResponse(BaseModel):
    available: bool
    generated_at: Optional[str] = None
    retrieval_metrics: list[dict[str, Any]] = Field(default_factory=list)
    summarization_metrics: list[dict[str, Any]] = Field(default_factory=list)
    per_query_results: list[dict[str, Any]] = Field(default_factory=list)
    chart_paths: list[str] = Field(default_factory=list)
    notes: str = ""
