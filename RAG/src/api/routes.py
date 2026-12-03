"""FastAPI REST endpoints for document management, search, summarization, and evaluation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.container import AppContainer, get_container
from src.llm.base import LLMProviderError
from src.llm.ollama_provider import OllamaProvider
from src.models.schemas import (
    DocumentRecord,
    EvaluationSummaryResponse,
    HealthResponse,
    IngestionResponse,
    SearchRequest,
    SearchResponse,
    SummarizeRequest,
    SummarizeResponse,
    SystemStatsResponse,
)

logger = logging.getLogger("rag.api")
router = APIRouter()


class IngestDirectoryRequest(BaseModel):
    directory: Optional[str] = None
    force_reindex: bool = False
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(container: AppContainer = Depends(get_container)) -> HealthResponse:
    stats = container.metadata_store.get_stats()
    cfg = container.settings
    ollama_ok = OllamaProvider(cfg.ollama_base_url, cfg.ollama_model).is_available()
    return HealthResponse(
        status="ok",
        indexed_documents=stats["indexed_documents"],
        total_chunks=stats["total_chunks"],
        default_llm_provider=cfg.llm_provider,
        default_llm_model=cfg.active_llm_model,
        embedding_model=cfg.embedding_model,
        reranker_enabled=cfg.enable_reranker,
        ollama_reachable=ollama_ok,
        openai_configured=bool(cfg.openai_api_key.strip()),
        gemini_configured=bool(cfg.gemini_api_key.strip()),
    )


@router.get("/stats", response_model=SystemStatsResponse, tags=["System"])
def system_stats(container: AppContainer = Depends(get_container)) -> SystemStatsResponse:
    stats = container.metadata_store.get_stats()
    cfg = container.settings
    return SystemStatsResponse(
        indexed_documents=stats["indexed_documents"],
        failed_documents=stats["failed_documents"],
        total_chunks=stats["total_chunks"],
        storage_dir=str(cfg.storage_path),
        last_ingested_at=stats["last_ingested_at"],
        embedding_model=cfg.embedding_model,
        llm_provider=cfg.llm_provider,
        llm_model=cfg.active_llm_model,
    )


@router.post(
    "/documents/upload",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
)
async def upload_documents(
    files: list[UploadFile] = File(...),
    force_reindex: bool = Query(default=False),
    chunk_size: Optional[int] = Query(default=None, ge=100, le=8000),
    chunk_overlap: Optional[int] = Query(default=None, ge=0, le=2000),
    container: AppContainer = Depends(get_container),
) -> IngestionResponse:
    if not files:
        raise HTTPException(status_code=400, detail="At least one file must be uploaded.")

    if chunk_size is not None and chunk_overlap is not None and chunk_overlap >= chunk_size:
        raise HTTPException(
            status_code=400, detail="chunk_overlap must be smaller than chunk_size."
        )

    saved_paths: list[Path] = []
    upload_dir = container.settings.raw_docs_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    for file in files:
        filename = Path(file.filename or "uploaded_document").name
        target_path = upload_dir / filename
        content = await file.read()
        target_path.write_bytes(content)
        saved_paths.append(target_path)

    return container.ingestion_pipeline.ingest_files(
        saved_paths,
        force_reindex=force_reindex,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


@router.post("/documents/ingest", response_model=IngestionResponse, tags=["Documents"])
def ingest_directory(
    payload: IngestDirectoryRequest,
    container: AppContainer = Depends(get_container),
) -> IngestionResponse:
    target_dir = (
        Path(payload.directory)
        if payload.directory
        else container.settings.raw_docs_path
    )
    if not target_dir.is_absolute():
        target_dir = (container.settings.project_root / target_dir).resolve()

    if not target_dir.exists() or not target_dir.is_dir():
        raise HTTPException(
            status_code=404, detail=f"Directory not found: {target_dir}"
        )

    supported = set(container.settings.supported_extensions)
    files = sorted(
        p for p in target_dir.rglob("*") if p.is_file() and p.suffix.lower() in supported
    )
    if not files:
        raise HTTPException(
            status_code=404,
            detail=f"No supported documents ({', '.join(sorted(supported))}) found in {target_dir}.",
        )

    return container.ingestion_pipeline.ingest_files(
        files,
        force_reindex=payload.force_reindex,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )


@router.get("/documents", response_model=list[DocumentRecord], tags=["Documents"])
def list_documents(container: AppContainer = Depends(get_container)) -> list[DocumentRecord]:
    return container.metadata_store.list_documents()


@router.post("/documents/reindex", tags=["Documents"])
def reindex_all(container: AppContainer = Depends(get_container)) -> dict:
    chunk_count = container.ingestion_pipeline.rebuild_all_indexes()
    return {"status": "reindexed", "total_chunks": chunk_count}


@router.delete("/documents/{document_id}", tags=["Documents"])
def delete_document(
    document_id: str,
    container: AppContainer = Depends(get_container),
) -> dict:
    deleted = container.ingestion_pipeline.delete_document(document_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Document '{document_id}' not found."
        )
    return {"status": "deleted", "document_id": document_id}


@router.get("/search/suggestions", response_model=list[str], tags=["Search"])
def search_suggestions(container: AppContainer = Depends(get_container)) -> list[str]:
    return container.retrieval_service.get_suggestions()


@router.post("/search", response_model=SearchResponse, tags=["Search"])
def search_documents(
    payload: SearchRequest,
    container: AppContainer = Depends(get_container),
) -> SearchResponse:
    return container.retrieval_service.search(
        query=payload.query,
        strategy=payload.strategy,
        top_k=payload.top_k,
        min_score=payload.min_score,
        use_reranker=payload.use_reranker,
    )


@router.post("/summarize", response_model=SummarizeResponse, tags=["Summarization"])
def summarize_documents(
    payload: SummarizeRequest,
    container: AppContainer = Depends(get_container),
) -> SummarizeResponse:
    try:
        return container.summarization_service.summarize(payload)
    except LLMProviderError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@router.get(
    "/evaluation/results",
    response_model=EvaluationSummaryResponse,
    tags=["Evaluation"],
)
def get_evaluation_results(
    container: AppContainer = Depends(get_container),
) -> EvaluationSummaryResponse:
    results_dir = container.settings.eval_path / "results"
    summary_file = results_dir / "evaluation_summary.json"
    if not summary_file.exists():
        return EvaluationSummaryResponse(
            available=False,
            notes="Evaluation has not been executed yet. Run `python scripts/run_evaluation.py`.",
        )

    data = json.loads(summary_file.read_text(encoding="utf-8"))
    return EvaluationSummaryResponse(**data)


@router.get("/evaluation/charts/{chart_name}", tags=["Evaluation"])
def get_evaluation_chart(
    chart_name: str,
    container: AppContainer = Depends(get_container),
) -> FileResponse:
    safe_name = Path(chart_name).name
    chart_path = container.settings.eval_path / "results" / safe_name
    if not chart_path.exists() or chart_path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Chart not found.")
    return FileResponse(chart_path)
