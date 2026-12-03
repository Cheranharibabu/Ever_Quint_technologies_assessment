"""Comprehensive audit tests covering Tasks 1, 2, 3, and 4."""

import httpx
import pytest

from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.agents.verifier import VerifierAgent
from app.config import Settings
from app.orchestrator import ReasoningOrchestrator
from app.schemas import ExecutionPlan, ExecutionResult, IntermediateResult
from app.services.llm_service import GeminiProvider, LLMService, LLMServiceError, MockLLMProvider


def test_task1_three_agents_execute_sequentially() -> None:
    """Confirm Planner, Executor, and Verifier are distinct stages and all three execute."""
    stages_called: list[str] = []
    base_mock = MockLLMProvider()

    def spy_handler(stage: str, sys_p: str, usr_p: str) -> str:
        stages_called.append(stage)
        return base_mock.generate(sys_p, usr_p, stage=stage)

    settings = Settings(llm_provider="mock", max_retries=2)
    llm = LLMService(settings, provider=MockLLMProvider(custom_handler=spy_handler))
    orch = ReasoningOrchestrator(settings=settings, llm_service=llm, enable_logging=False)

    resp = orch.solve("If a train leaves at 14:30 and arrives at 18:05, how long is the journey?")
    assert resp.status == "success"
    assert stages_called == ["planner", "executor", "verifier"]


def test_task1_verifier_independently_rejects_answer_mismatch() -> None:
    """Confirm Verifier independently catches a mismatch between computed numeric_value and proposed_answer."""
    verifier = VerifierAgent(LLMService(Settings(llm_provider="mock")))
    plan = ExecutionPlan(
        problem_type="arithmetic",
        concise_plan="Add 2 and 3.",
        steps=[{"step_number": 1, "action": "Add 2 and 3."}],
    )
    bad_exec = ExecutionResult(
        status="solved",
        proposed_answer="99",
        numeric_value=5.0,
        unit="items",
        short_explanation="2 plus 3 equals 5.",
        intermediate_results=[
            IntermediateResult(step="add", operation="add", inputs={"a": 2, "b": 3}, result=5, formatted="5")
        ],
    )
    ver = verifier.verify("What is 2 + 3?", plan, bad_exec)
    assert ver.passed is False
    assert any(c.check_name == "Answer-calculation consistency" and not c.passed for c in ver.checks)


def test_task2_configurable_retry_exhaustion_count() -> None:
    """Confirm retry limit is strictly respected and final retry count is accurate."""
    for configured_max in (1, 2):
        bad_verifier = MockLLMProvider(
            custom_handler=lambda stage, s, u: (
                '{"passed": false, "checks": [{"check_name": "Reject", "passed": false, "details": "Bad"}], "feedback": "Try again"}'
                if stage == "verifier"
                else MockLLMProvider().generate(s, u, stage=stage)
            )
        )
        settings = Settings(llm_provider="mock", max_retries=configured_max)
        orch = ReasoningOrchestrator(
            settings=settings,
            llm_service=LLMService(settings, provider=bad_verifier),
            enable_logging=False,
        )
        resp = orch.solve("What is 10 + 5?")
        assert resp.status == "failed"
        assert resp.metadata.retries == configured_max


@pytest.mark.parametrize(
    ("question", "expected_status", "expected_substring"),
    [
        (
            "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?",
            "success",
            "3 hours 35 minutes",
        ),
        (
            "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?",
            "success",
            "9 apples",
        ),
        (
            "I am free from 09:00 to 17:00 except for busy meetings at 10:30 to 11:30 and 13:00 to 14:30. Which slots fit a 60-minute meeting?",
            "success",
            "09:00-10:30",
        ),
        (
            "Available slots are 09:00 to 10:00, 10:30 to 11:15, and 14:00 to 15:30. Which slots fit a 60-minute meeting?",
            "success",
            "14:00-15:30",
        ),
        (
            "A store offers a 15% discount on a $200 product. What is the final price?",
            "success",
            "$170",
        ),
        (
            "A store sells 4 shirts at $25 each plus a $10 shipping fee. What is the total cost?",
            "success",
            "$110",
        ),
        (
            "A night train leaves at 22:45 and arrives the next morning at 06:15. How long is the journey?",
            "success",
            "7 hours 30 minutes",
        ),
        (
            "What is 100 / 0?",
            "failed",
            "Division by zero",
        ),
        (
            "A shirt costs $40 after an unspecified discount, plus tax. What was the original price?",
            "failed",
            "Insufficient information",
        ),
        (
            "A box holds at most 10 items, and it currently contains 12 red balls and 3 blue balls. How many more balls can fit?",
            "failed",
            "Impossible",
        ),
    ],
)
def test_task3_all_required_math_and_logic_scenarios(
    question: str,
    expected_status: str,
    expected_substring: str,
) -> None:
    orch = ReasoningOrchestrator(settings=Settings(llm_provider="mock", max_retries=2), enable_logging=False)
    resp = orch.solve(question)
    assert resp.status == expected_status
    assert expected_substring.lower() in resp.answer.lower()


def test_task4_gemini_model_prefix_and_404_message(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        llm_provider="gemini",
        gemini_api_key="AIzaDummyKey1234567890",
        gemini_model="models/gemini-3.5-flash-lite",
    )
    provider = GeminiProvider(settings)
    assert provider._model == "gemini-3.5-flash-lite"

    class _Fake404:
        status_code = 404

        @staticmethod
        def json() -> dict:
            return {"error": {"message": "Model not found"}}

    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: _Fake404())
    with pytest.raises(LLMServiceError, match="HTTP 404: Model not found"):
        provider.generate("sys", "usr")
