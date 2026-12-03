"""Application configuration loaded from environment variables and defaults."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings for ingestion, indexing, retrieval, LLM, API, and UI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = Path("data")
    raw_docs_dir: Path = Path("data/raw")
    storage_dir: Path = Path("data/storage")
    eval_dir: Path = Path("evaluation")

    # Ingestion & Chunking
    chunk_size: int = Field(default=800, ge=100, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)
    min_chunk_chars: int = Field(default=40, ge=10, le=500)
    supported_extensions: tuple[str, ...] = (".pdf", ".docx", ".txt", ".csv", ".md")

    # Embeddings & Reranking
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    enable_reranker: bool = False

    # Retrieval
    default_top_k: int = Field(default=5, ge=1, le=50)
    min_semantic_score: float = Field(default=0.25, ge=-1.0, le=1.0)
    min_keyword_score: float = Field(default=0.0, ge=0.0)
    rrf_k: int = Field(default=60, ge=1, le=200)

    # LLM Providers
    llm_provider: Literal["ollama", "openai", "gemini"] = "gemini"
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    gemini_model: str = "gemini-2.5-flash"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_base_url: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    llm_timeout_seconds: int = Field(default=120, ge=5, le=600)

    @property
    def active_llm_model(self) -> str:
        """Return configured model name for the active default LLM provider."""
        models = {
            "gemini": self.gemini_model,
            "openai": self.openai_model,
            "ollama": self.ollama_model,
        }
        return models.get(self.llm_provider, self.ollama_model)

    # API & UI
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths against project_root."""
        return path if path.is_absolute() else (self.project_root / path).resolve()

    @property
    def raw_docs_path(self) -> Path:
        return self.resolve_path(self.raw_docs_dir)

    @property
    def storage_path(self) -> Path:
        return self.resolve_path(self.storage_dir)

    @property
    def eval_path(self) -> Path:
        return self.resolve_path(self.eval_dir)

    @property
    def db_path(self) -> Path:
        return self.storage_path / "rag_metadata.db"

    @property
    def faiss_index_path(self) -> Path:
        return self.storage_path / "chunks.faiss"

    @property
    def bm25_index_path(self) -> Path:
        return self.storage_path / "bm25_index.pkl"

    @property
    def embedding_cache_path(self) -> Path:
        return self.storage_path / "embedding_cache.sqlite"

    def ensure_directories(self) -> None:
        """Create required directories if missing."""
        self.raw_docs_path.mkdir(parents=True, exist_ok=True)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        (self.eval_path / "results").mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings
