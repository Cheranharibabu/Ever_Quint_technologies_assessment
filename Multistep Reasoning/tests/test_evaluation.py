"""Parametrized Pytest suite verifying all 15 evaluation cases."""

import pytest

from app.config import Settings
from app.orchestrator import ReasoningOrchestrator
from evaluation.dataset import EVALUATION_CASES, EvaluationCase
from evaluation.run_evaluation import evaluate_case


@pytest.mark.parametrize("case", EVALUATION_CASES, ids=[c.case_id for c in EVALUATION_CASES])
def test_evaluation_case(case: EvaluationCase) -> None:
    orchestrator = ReasoningOrchestrator(
        settings=Settings(llm_provider="mock", max_retries=2),
        enable_logging=False,
    )
    result = evaluate_case(orchestrator, case)
    assert result["actual_status"] == case.expected_status, (
        f"{case.case_id} status mismatch: {result['actual_status']} != {case.expected_status} "
        f"(answer={result['actual_answer']})"
    )
    assert result["test_passed"] is True, (
        f"{case.case_id} answer mismatch: expected substring {case.expected_answer_contains!r}, "
        f"got {result['actual_answer']!r}"
    )
