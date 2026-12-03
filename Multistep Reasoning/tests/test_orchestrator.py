"""Unit and integration tests for ReasoningOrchestrator, retries, error handling, and logging."""

import json
from pathlib import Path

from app.config import Settings
from app.orchestrator import ReasoningOrchestrator
from app.services.llm_service import LLMService, MockLLMProvider
from app.services.logging_service import ExecutionLogService


def test_orchestrator_success_and_jsonl_logging(tmp_path: Path) -> None:
    log_path = tmp_path / "runs.jsonl"
    settings = Settings(llm_provider="mock", max_retries=2, log_file=str(log_path))
    log_service = ExecutionLogService(log_file=log_path, log_level="WARNING")
    orchestrator = ReasoningOrchestrator(settings=settings, log_service=log_service, enable_logging=True)

    resp = orchestrator.solve(
        "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?"
    )
    assert resp.status == "success"
    assert resp.answer == "9 apples"
    assert resp.metadata.retries == 0
    assert all(c.passed for c in resp.metadata.checks)

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["status"] == "success"
    assert logged["retries"] == 0
    assert logged["final_response"]["answer"] == "9 apples"


def test_orchestrator_retry_recovers_after_verification_failure(tmp_path: Path) -> None:
    """Attempt 0 produces wrong multiplier (3 instead of 2) -> Verifier fails -> Attempt 1 fixes it -> retries == 1."""
    attempt_counter = {"executor_calls": 0}

    def scripted_handler(stage: str, sys_p: str, usr_p: str) -> str:
        if stage == "planner":
            return json.dumps(
                {
                    "problem_type": "multi_step",
                    "extracted_entities": {"red": 3, "multiplier": 2},
                    "units": ["apples"],
                    "constraints": [],
                    "ambiguities_or_missing_info": [],
                    "is_ambiguous": False,
                    "is_impossible": False,
                    "concise_plan": "Multiply red apples by 2 and add to red apples.",
                    "steps": [{"step_number": 1, "action": "Calculate green apples and sum."}],
                }
            )
        if stage == "executor":
            attempt_counter["executor_calls"] += 1
            if attempt_counter["executor_calls"] == 1:
                # Deliberately wrong calculation (3 * 5 = 15 + 3 = 18)
                return json.dumps(
                    {
                        "status": "solved",
                        "operations": [
                            {"operation": "multiply", "args": {"a": 3, "b": 5}, "store_as": "green"},
                            {"operation": "add", "args": {"a": 3, "b": "$green"}, "store_as": "total"},
                        ],
                        "result_variable": "total",
                        "unit": "apples",
                        "answer_template": "{total} apples",
                        "explanation_template": "Total is {total} apples.",
                    }
                )
            return json.dumps(
                {
                    "status": "solved",
                    "operations": [
                        {"operation": "multiply", "args": {"a": 3, "b": 2}, "store_as": "green"},
                        {"operation": "add", "args": {"a": 3, "b": "$green"}, "store_as": "total"},
                    ],
                    "result_variable": "total",
                    "unit": "apples",
                    "answer_template": "{total} apples",
                    "explanation_template": "Alice has 3 red and 6 green apples, totaling 9 apples.",
                }
            )
        if stage == "verifier":
            payload = json.loads(usr_p[usr_p.find("{") :])
            ans = payload["execution_result"]["proposed_answer"]
            if "18" in ans:
                return json.dumps(
                    {
                        "passed": False,
                        "checks": [
                            {
                                "check_name": "Semantic and constraint alignment",
                                "passed": False,
                                "details": "Used multiplier 5 instead of twice (2).",
                            }
                        ],
                        "feedback": "Use multiplier 2 for 'twice as many', not 5.",
                    }
                )
            return json.dumps(
                {
                    "passed": True,
                    "checks": [
                        {
                            "check_name": "Semantic and constraint alignment",
                            "passed": True,
                            "details": "Verified 3 + 6 = 9 apples.",
                        }
                    ],
                    "feedback": "",
                }
            )
        raise AssertionError(f"Unexpected stage {stage}")

    provider = MockLLMProvider(custom_handler=scripted_handler)
    settings = Settings(llm_provider="mock", max_retries=2, log_file=str(tmp_path / "retry.jsonl"))
    orchestrator = ReasoningOrchestrator(
        settings=settings,
        llm_service=LLMService(settings, provider=provider),
        enable_logging=False,
    )
    resp = orchestrator.solve("Alice has 3 red apples and twice as many green apples as red. How many apples?")
    assert resp.status == "success"
    assert resp.answer == "9 apples"
    assert resp.metadata.retries == 1


def test_orchestrator_retry_exhaustion_returns_failed() -> None:
    """When verification always fails, Orchestrator stops after max_retries=2 and returns status='failed'."""
    def always_wrong_verifier(stage: str, sys_p: str, usr_p: str) -> str:
        if stage == "verifier":
            return json.dumps(
                {
                    "passed": False,
                    "checks": [
                        {
                            "check_name": "Forced failure check",
                            "passed": False,
                            "details": "Verification rejected output.",
                        }
                    ],
                    "feedback": "Recheck result.",
                }
            )
        return MockLLMProvider().generate(sys_p, usr_p, stage=stage)

    settings = Settings(llm_provider="mock", max_retries=2)
    orchestrator = ReasoningOrchestrator(
        settings=settings,
        llm_service=LLMService(settings, provider=MockLLMProvider(custom_handler=always_wrong_verifier)),
        enable_logging=False,
    )
    resp = orchestrator.solve("What is 5 + 7?")
    assert resp.status == "failed"
    assert resp.metadata.retries == 2


def test_orchestrator_handles_empty_and_missing_key_gracefully() -> None:
    orchestrator = ReasoningOrchestrator(settings=Settings(llm_provider="mock"), enable_logging=False)
    empty_resp = orchestrator.solve("   ")
    assert empty_resp.status == "failed"
    assert empty_resp.metadata.retries == 0

    bad_cfg = Settings(llm_provider="gemini", gemini_api_key="")
    bad_orch = ReasoningOrchestrator(settings=bad_cfg, enable_logging=False)
    cfg_resp = bad_orch.solve("What is 2 + 2?")
    assert cfg_resp.status == "failed"
    assert "GEMINI_API_KEY" in cfg_resp.reasoning_visible_to_user


def test_orchestrator_recovers_from_malformed_llm_json() -> None:
    calls = {"planner": 0}

    def flaky_planner(stage: str, sys_p: str, usr_p: str) -> str:
        if stage == "planner":
            calls["planner"] += 1
            if calls["planner"] == 1:
                return "not valid json {{"
        return MockLLMProvider().generate(sys_p, usr_p, stage=stage)

    settings = Settings(llm_provider="mock", max_retries=2)
    orchestrator = ReasoningOrchestrator(
        settings=settings,
        llm_service=LLMService(settings, provider=MockLLMProvider(custom_handler=flaky_planner)),
        enable_logging=False,
    )
    resp = orchestrator.solve("Liam has 18 stickers and receives 27 more stickers. How many stickers does he have altogether?")
    assert resp.status == "success"
    assert resp.answer == "45"
    assert resp.metadata.retries == 1

