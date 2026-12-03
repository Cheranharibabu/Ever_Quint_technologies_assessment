"""Integration tests for FastAPI endpoints using TestClient and isolated container."""

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.main import create_app
from src.container import get_container
from src.llm.base import LLMProvider
from src.summarization.summarizer import SummarizationService


class MockAPISummaryLLM(LLMProvider):
    provider_name = "mock"
    model_name = "mock-api-llm"

    def is_available(self) -> bool:
        return True

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> str:
        return "API grounded summary citing source [1]."


def _build_test_client(test_container) -> TestClient:
    test_container.summarization_service = SummarizationService(
        settings=test_container.settings,
        retrieval_service=test_container.retrieval_service,
        provider_factory=lambda cfg, pname, mname: MockAPISummaryLLM(),
    )
    app = create_app()
    app.dependency_overrides[get_container] = lambda: test_container
    return TestClient(app)


def test_api_end_to_end_flow(test_container, sample_files: dict[str, Path]) -> None:
    client = _build_test_client(test_container)

    # 1. Health & Stats
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # 2. Upload multi-format documents
    files_payload = [
        ("files", (sample_files["pdf"].name, sample_files["pdf"].read_bytes(), "application/pdf")),
        ("files", (sample_files["txt"].name, sample_files["txt"].read_bytes(), "text/plain")),
    ]
    up = client.post("/documents/upload", files=files_payload)
    assert up.status_code == 201
    up_data = up.json()
    assert up_data["indexed_count"] == 2

    # 3. List documents
    docs = client.get("/documents")
    assert docs.status_code == 200
    assert len(docs.json()) == 2

    # 4. Search & Suggestions
    sugs = client.get("/search/suggestions")
    assert sugs.status_code == 200
    assert len(sugs.json()) >= 2

    search = client.post(
        "/search",
        json={"query": "Reciprocal Rank Fusion BM25", "strategy": "hybrid", "top_k": 3},
    )
    assert search.status_code == 200
    assert search.json()["total_results"] >= 1

    # 5. Summarize
    summ = client.post(
        "/summarize",
        json={
            "query": "Explain Reciprocal Rank Fusion and BM25.",
            "strategy": "hybrid",
            "top_k": 3,
            "summary_length": "medium",
        },
    )
    assert summ.status_code == 200
    summ_data = summ.json()
    assert summ_data["evidence_found"] is True
    assert len(summ_data["citations"]) >= 1

    # 6. Delete document & 404 check
    doc_id = docs.json()[0]["document_id"]
    del_resp = client.delete(f"/documents/{doc_id}")
    assert del_resp.status_code == 200

    missing_del = client.delete("/documents/nonexistent_doc")
    assert missing_del.status_code == 404

    # 7. Validation check on upload
    bad_upload = client.post(
        "/documents/upload?chunk_size=200&chunk_overlap=250",
        files=[("files", ("a.txt", b"hello world content test", "text/plain"))],
    )
    assert bad_upload.status_code == 400
