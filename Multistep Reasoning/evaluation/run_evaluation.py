"""Run the 15-case evaluation suite, save JSONL logs, and generate evaluation_report.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.config import Settings
from app.orchestrator import ReasoningOrchestrator
from app.services.logging_service import ExecutionLogService
from evaluation.dataset import EVALUATION_CASES, EvaluationCase


def evaluate_case(orchestrator: ReasoningOrchestrator, case: EvaluationCase) -> dict[str, Any]:
    """Execute one evaluation case and check status and expected answer behavior."""
    response = orchestrator.solve(case.question)
    status_ok = response.status == case.expected_status
    answer_ok = case.expected_answer_contains.lower() in response.answer.lower()
    test_passed = status_ok and answer_ok

    all_checks_passed = all(c.passed for c in response.metadata.checks) if response.metadata.checks else False
    return {
        "case_id": case.case_id,
        "category": case.category,
        "topic": case.topic,
        "question": case.question,
        "expected_behavior": case.expected_behavior,
        "expected_status": case.expected_status,
        "actual_status": response.status,
        "actual_answer": response.answer,
        "verification_passed": all_checks_passed,
        "retries": response.metadata.retries,
        "test_passed": test_passed,
        "final_json": response.model_dump(),
    }


def run_evaluation(
    log_file: str | Path = "logs/example_runs.jsonl",
    report_file: str | Path = "evaluation/evaluation_report.md",
    reset_log: bool = True,
) -> dict[str, Any]:
    """Run all evaluation cases, write JSONL logs, and generate Markdown report."""
    log_path = Path(log_file)
    if reset_log and log_path.exists():
        log_path.unlink()

    settings = Settings(llm_provider="mock", max_retries=2, temperature=0.0, log_file=str(log_path))
    log_service = ExecutionLogService(log_file=log_path, log_level="WARNING")
    orchestrator = ReasoningOrchestrator(settings=settings, log_service=log_service, enable_logging=True)

    results = [evaluate_case(orchestrator, case) for case in EVALUATION_CASES]

    total_tests = len(results)
    passed_tests = sum(1 for r in results if r["test_passed"])
    failed_tests = total_tests - passed_tests
    success_pct = round((passed_tests / total_tests) * 100, 2) if total_tests else 0.0

    verification_passed_count = sum(1 for r in results if r["verification_passed"])
    total_retries = sum(r["retries"] for r in results)
    avg_retries = round(total_retries / total_tests, 2) if total_tests else 0.0

    lines = [
        "# Evaluation Report — Multi-Step Reasoning Agent with Self-Checking",
        "",
        "## Summary Metrics",
        "",
        f"- **Total Tests**: {total_tests} (10 Easy, 5 Tricky)",
        f"- **Passed Tests**: {passed_tests}",
        f"- **Failed Tests**: {failed_tests}",
        f"- **Success Percentage**: {success_pct:.2f}%",
        f"- **Verification Checks Passed**: {verification_passed_count}/{total_tests} ({round((verification_passed_count / total_tests) * 100, 2):.2f}%)",
        f"- **Total Retries Used**: {total_retries} (Average: {avg_retries} per question)",
        f"- **Execution Log File**: `{log_path.as_posix()}`",
        "",
        "## Detailed Test Results",
        "",
        "| ID | Category | Topic | Expected | Actual Answer | Status | Verification | Retries | Result |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for r in results:
        ver_label = "Passed" if r["verification_passed"] else "Failed"
        res_label = "PASS" if r["test_passed"] else "FAIL"
        ans_escaped = r["actual_answer"].replace("|", "\\|")
        lines.append(
            f"| {r['case_id']} | {r['category']} | {r['topic']} | `{r['expected_status']}` | "
            f"{ans_escaped} | `{r['actual_status']}` | {ver_label} | {r['retries']} | **{res_label}** |"
        )

    lines.extend(["", "## Per-Case JSON Records", ""])
    for r in results:
        lines.extend(
            [
                f"### {r['case_id']}: {r['topic']} ({r['category'].title()})",
                f"- **Question**: {r['question']}",
                f"- **Expected Behavior**: {r['expected_behavior']}",
                f"- **Test Status**: {'PASS' if r['test_passed'] else 'FAIL'}",
                "",
                "```json",
                json.dumps(r["final_json"], ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## Known Limitations",
            "",
            "1. **Mock Provider NLU Coverage**: The offline `MockLLMProvider` uses deterministic pattern rules optimized for common word-problem structures; arbitrary novel phrasings rely on live LLM providers (`gemini` or `openai`).",
            "2. **Implicit World Knowledge**: Questions omitting unit conversions or external facts not stated in the prompt require explicit clarification or live LLM interpretation.",
            "3. **Single-Turn Scope**: The agent solves self-contained questions in one API call without multi-turn user clarification.",
            "",
        ]
    )

    report_path = Path(report_file)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    return {
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "success_percentage": success_pct,
        "verification_passed_count": verification_passed_count,
        "total_retries": total_retries,
        "results": results,
    }


if __name__ == "__main__":
    summary = run_evaluation()
    print(
        f"Evaluation finished: {summary['passed_tests']}/{summary['total_tests']} passed "
        f"({summary['success_percentage']}%)"
    )
