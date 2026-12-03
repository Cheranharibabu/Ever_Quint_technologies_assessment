"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import router
from src.container import get_container
from src.logging_config import configure_logging

configure_logging()
logger = logging.getLogger("rag.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    container = get_container()
    logger.info(
        "RAG API initialized | storage=%s | indexed_chunks=%d",
        container.settings.storage_path,
        container.vector_store.size,
    )
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Hybrid RAG Document Search & Summarization API",
        description=(
            "End-to-end RAG system supporting multi-format document ingestion, "
            "BM25 + FAISS Hybrid RRF retrieval, Cross-Encoder reranking, grounded "
            "LLM summarization (OpenAI & Ollama), and automated evaluation."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error for %s %s", request.method, request.url)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Internal server error: {exc}"},
        )

    return app


app = create_app()
