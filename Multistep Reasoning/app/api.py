"""FastAPI backend exposing /, /health, and /solve endpoints."""

from __future__ import annotations

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse

from app.config import Settings, get_settings
from app.orchestrator import ReasoningOrchestrator
from app.schemas import ResponseMetadata, SolveRequest, SolveResponse, VerificationCheck

app = FastAPI(
    title="Multi-Step Reasoning Agent with Self-Checking",
    version="1.0.0",
    description=(
        "Production-style three-stage reasoning agent (Planner -> Executor -> Verifier) "
        "with deterministic Python math/time verification and bounded retry self-correction."
    ),
)


def get_orchestrator(settings: Settings = Depends(get_settings)) -> ReasoningOrchestrator:
    """FastAPI dependency returning a configured ReasoningOrchestrator."""
    return ReasoningOrchestrator(settings=settings)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON response on unexpected unhandled exceptions."""
    fallback = SolveResponse(
        answer="Internal error while processing the request.",
        status="failed",
        reasoning_visible_to_user="An unexpected internal error occurred.",
        metadata=ResponseMetadata(
            plan="Request failed before completion.",
            checks=[
                VerificationCheck(
                    check_name="Unhandled exception guard",
                    passed=False,
                    details=type(exc).__name__,
                )
            ],
            retries=0,
        ),
    )
    return JSONResponse(status_code=500, content=fallback.model_dump())


@app.get("/", summary="Application metadata")
def read_root(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    """Return basic application information."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "provider": settings.llm_provider,
        "model": settings.active_model_name(),
        "endpoints": {
            "health": "/health",
            "solve": "/solve",
            "docs": "/docs",
        },
    }


@app.get("/health", summary="Application health check")
def health_check(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    """Return service health and redacted configuration status."""
    return {
        "status": "healthy",
        **settings.masked_summary(),
    }


@app.post("/solve", response_model=SolveResponse, summary="Solve a multi-step reasoning question")
def solve_question(
    payload: SolveRequest,
    orchestrator: ReasoningOrchestrator = Depends(get_orchestrator),
) -> SolveResponse:
    """Run Planner -> Executor -> Verifier with self-checking and return final JSON response."""
    return orchestrator.solve(payload.question)
