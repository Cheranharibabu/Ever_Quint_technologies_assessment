"""Unit tests for PlannerAgent, ExecutorAgent, and independent VerifierAgent."""

import json

import pytest

from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.agents.verifier import VerifierAgent
from app.config import Settings
from app.schemas import ExecutionPlan, ExecutionResult, IntermediateResult
from app.services.llm_service import LLMResponseError, LLMService, MockLLMProvider


def test_planner_generates_structured_plan_without_solving() -> None:
    llm = LLMService(Settings(llm_provider="mock"))
    planner = PlannerAgent(llm)
    plan = planner.create_plan("If a train leaves at 14:30 and arrives at 18:05, how long is the journey?")
    assert plan.problem_type == "time_duration"
    assert len(plan.steps) >= 2
    assert "3 hours 35 minutes" not in plan.concise_plan
    assert "215" not in plan.concise_plan


def test_planner_rejects_malformed_json() -> None:
    bad_provider = MockLLMProvider(custom_handler=lambda stage, s, u: "{broken json")
    planner = PlannerAgent(LLMService(Settings(llm_provider="mock"), provider=bad_provider))
    with pytest.raises(LLMResponseError):
        planner.create_plan("What is 2 + 2?")


def test_executor_uses_deterministic_calculations() -> None:
    llm = LLMService(Settings(llm_provider="mock"))
    planner = PlannerAgent(llm)
    executor = ExecutorAgent(llm)
    q = "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?"
    plan = planner.create_plan(q)
    res = executor.execute(q, plan)
    assert res.status == "solved"
    assert res.proposed_answer == "9 apples"
    assert res.numeric_value == 9.0
    assert len(res.intermediate_results) == 2


def test_verifier_catches_tampered_math_and_cot_leaks() -> None:
    llm = LLMService(Settings(llm_provider="mock"))
    planner = PlannerAgent(llm)
    executor = ExecutorAgent(llm)
    verifier = VerifierAgent(llm)

    q = "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"
    plan = planner.create_plan(q)
    exec_res = executor.execute(q, plan)

    # Tamper with intermediate result to simulate corrupted calculation
    tampered = exec_res.model_copy(deep=True)
    tampered.intermediate_results[0] = IntermediateResult(
        step="tampered",
        operation="time_difference",
        inputs={"start_time": "14:30", "end_time": "18:05"},
        result={"minutes": 999},
        formatted="999 minutes",
    )
    tampered.proposed_answer = "999 minutes"
    tampered.numeric_value = 999.0

    ver_res = verifier.verify(q, plan, tampered)
    assert ver_res.passed is False
    assert any(not c.passed for c in ver_res.checks)
    assert ver_res.feedback

    # Test CoT leak guard
    leaked = exec_res.model_copy(deep=True)
    leaked.short_explanation = "Let's think step by step: internal scratchpad says 215."
    ver_leak = verifier.verify(q, plan, leaked)
    assert ver_leak.passed is False
    assert any(c.check_name == "Privacy & chain-of-thought guard" and not c.passed for c in ver_leak.checks)


def test_verifier_catches_fabricated_answer_on_ambiguous_plan() -> None:
    llm = LLMService(Settings(llm_provider="mock"))
    verifier = VerifierAgent(llm)
    plan = ExecutionPlan(
        problem_type="ambiguous",
        is_ambiguous=True,
        ambiguities_or_missing_info=["Missing discount rate"],
        concise_plan="Report ambiguity.",
        steps=[{"step_number": 1, "action": "Check inputs"}],
    )
    fabricated = ExecutionResult(
        status="solved",
        proposed_answer="$50",
        numeric_value=50.0,
        short_explanation="Assuming a 20% discount, the price is $50.",
    )
    ver_res = verifier.verify("A shirt costs $40 after an unspecified discount. Original price?", plan, fabricated)
    assert ver_res.passed is False
