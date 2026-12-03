"""Tests for FastAPI endpoints and interactive CLI."""

import io

from fastapi.testclient import TestClient

from app.api import app, get_orchestrator
from app.config import Settings
from app.main import run_cli
from app.orchestrator import ReasoningOrchestrator


def _override_orchestrator() -> ReasoningOrchestrator:
    return ReasoningOrchestrator(settings=Settings(llm_provider="mock"), enable_logging=False)


def test_api_root_health_and_solve() -> None:
    app.dependency_overrides[get_orchestrator] = _override_orchestrator
    try:
        client = TestClient(app)

        root_res = client.get("/")
        assert root_res.status_code == 200
        assert "name" in root_res.json()

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "healthy"

        solve_res = client.post(
            "/solve",
            json={
                "question": "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?"
            },
        )
        assert solve_res.status_code == 200
        body = solve_res.json()
        assert body["status"] == "success"
        assert body["answer"] == "9 apples"
        assert set(body.keys()) == {"answer", "status", "reasoning_visible_to_user", "metadata"}
        assert set(body["metadata"].keys()) == {"plan", "checks", "retries"}

        bad_req = client.post("/solve", json={"question": "   "})
        assert bad_req.status_code == 422

        impossible_res = client.post(
            "/solve",
            json={
                "question": "A box holds at most 10 items, and it currently contains 12 red balls and 3 blue balls. How many more balls can fit?"
            },
        )
        assert impossible_res.status_code == 200
        assert impossible_res.json()["status"] == "failed"
    finally:
        app.dependency_overrides.clear()


def test_streamlit_module_imports_cleanly() -> None:
    import ui.streamlit_app as streamlit_app

    assert hasattr(streamlit_app, "main")
    assert len(streamlit_app.EXAMPLE_QUESTIONS) >= 5


def test_cli_multiple_questions_and_clean_exit(monkeypatch, capsys) -> None:
    inputs = iter([
        "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?",
        "exit",
    ])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    orch = ReasoningOrchestrator(settings=Settings(llm_provider="mock"), enable_logging=False)
    run_cli(orchestrator=orch)
    captured = capsys.readouterr().out
    assert "3 hours 35 minutes" in captured
    assert "Goodbye!" in captured
    assert "chain-of-thought" not in captured.lower()
