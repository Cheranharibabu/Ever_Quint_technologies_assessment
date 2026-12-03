"""Independent Verifier Agent: validates calculations, time boundaries, constraints, and semantics."""

from __future__ import annotations

import re
from typing import Any

from app.prompts.verifier_prompt import build_verifier_prompt
from app.schemas import ExecutionPlan, ExecutionResult, VerificationCheck, VerificationResult
from app.services.calculation_service import CalculationError, CalculationService
from app.services.llm_service import LLMResponseError, LLMService

_COT_LEAK_PATTERNS = [
    re.compile(r"\blet'?s think step by step\b", re.IGNORECASE),
    re.compile(r"\bchain[- ]of[- ]thought\b", re.IGNORECASE),
    re.compile(r"<thought>", re.IGNORECASE),
    re.compile(r"\binternal scratchpad\b", re.IGNORECASE),
]

_TIME_TOKEN_RE = re.compile(r"\b(\d{1,2}:\d{2}(?:\s*(?:AM|PM|am|pm))?|\d{1,2}\s*(?:AM|PM|am|pm))\b")


class VerifierAgent:
    """Stage 3 Agent: independently verifies Executor output via Python checks + independent LLM check."""

    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def verify(
        self,
        question: str,
        plan: ExecutionPlan,
        execution_result: ExecutionResult,
    ) -> VerificationResult:
        """Run independent deterministic and semantic checks against the proposed solution."""
        checks: list[VerificationCheck] = []
        feedback_items: list[str] = []

        # Check 1: Structural & privacy hygiene check (no empty answer, no leaked CoT)
        struct_check = self._check_structure_and_privacy(execution_result)
        checks.append(struct_check)
        if not struct_check.passed:
            feedback_items.append(struct_check.details)

        # Check 2: Independent deterministic replay of executed operations
        replay_check = self._check_deterministic_replay(execution_result)
        checks.append(replay_check)
        if not replay_check.passed:
            feedback_items.append(replay_check.details)

        # Check 3: Independent time / boundary / numeric cross-check from the raw question
        cross_check = self._check_independent_question_validation(question, plan, execution_result)
        if cross_check is not None:
            checks.append(cross_check)
            if not cross_check.passed:
                feedback_items.append(cross_check.details)

        # Check 4: Independent LLM semantic & explanation consistency check
        llm_checks, llm_feedback = self._run_independent_llm_check(question, execution_result)
        checks.extend(llm_checks)
        if llm_feedback:
            feedback_items.append(llm_feedback)

        all_passed = all(c.passed for c in checks)
        combined_feedback = " ".join(dict.fromkeys(item.strip() for item in feedback_items if item.strip()))
        return VerificationResult(
            passed=all_passed,
            checks=checks,
            feedback=combined_feedback if not all_passed else "",
            verified_answer=execution_result.proposed_answer if all_passed else None,
        )

    @staticmethod
    def _check_structure_and_privacy(execution_result: ExecutionResult) -> VerificationCheck:
        answer = execution_result.proposed_answer.strip()
        explanation = execution_result.short_explanation.strip()
        if not answer or not explanation:
            return VerificationCheck(
                check_name="Response completeness check",
                passed=False,
                details="Proposed answer or short explanation is empty.",
            )

        if "{" in answer or "}" in answer or "{" in explanation or "}" in explanation:
            return VerificationCheck(
                check_name="Template resolution check",
                passed=False,
                details="Unresolved template placeholder detected in answer or explanation.",
            )

        combined = f"{answer}\n{explanation}"
        for pattern in _COT_LEAK_PATTERNS:
            if pattern.search(combined):
                return VerificationCheck(
                    check_name="Privacy & chain-of-thought guard",
                    passed=False,
                    details="User-visible output contains forbidden internal reasoning markers.",
                )

        return VerificationCheck(
            check_name="Response completeness check",
            passed=True,
            details="Final answer and short explanation are non-empty and free of private chain-of-thought.",
        )

    @staticmethod
    def _check_deterministic_replay(execution_result: ExecutionResult) -> VerificationCheck:
        if execution_result.status in {"ambiguous", "impossible"} and not execution_result.operations_executed:
            return VerificationCheck(
                check_name="Calculation validation",
                passed=True,
                details=f"No arithmetic operations executed because problem was flagged as {execution_result.status}.",
            )

        context: dict[str, Any] = {}
        try:
            for idx, op in enumerate(execution_result.operations_executed, start=1):
                # Resolve references independently
                resolved_args: dict[str, Any] = {}
                for k, v in op.args.items():
                    if isinstance(v, str) and v.startswith("$"):
                        parts = v[1:].split(".")
                        curr: Any = context
                        for part in parts:
                            curr = curr[part]
                        resolved_args[k] = curr
                    elif isinstance(v, list):
                        resolved_args[k] = [
                            context[item[1:]] if isinstance(item, str) and item.startswith("$") else item
                            for item in v
                        ]
                    else:
                        resolved_args[k] = v

                recomputed = CalculationService.execute_operation(
                    operation=op.operation,
                    args=resolved_args,
                    context=context,
                )
                var_name = op.store_as or f"step_{idx}"
                context[var_name] = recomputed

                if idx - 1 < len(execution_result.intermediate_results):
                    recorded = execution_result.intermediate_results[idx - 1].result
                    if isinstance(recomputed, (int, float)) and isinstance(recorded, (int, float)):
                        if abs(float(recomputed) - float(recorded)) > 1e-6:
                            return VerificationCheck(
                                check_name="Calculation validation",
                                passed=False,
                                details=(
                                    f"Independent recalculation mismatch at '{op.operation}': "
                                    f"expected {recomputed}, got {recorded}."
                                ),
                            )
                    elif isinstance(recomputed, dict) and isinstance(recorded, dict):
                        for key in ("minutes", "end_time", "available"):
                            if key in recomputed and recomputed[key] != recorded.get(key):
                                return VerificationCheck(
                                    check_name="Calculation validation",
                                    passed=False,
                                    details=(
                                        f"Independent recalculation mismatch at '{op.operation}' ({key}): "
                                        f"expected {recomputed[key]}, got {recorded.get(key)}."
                                    ),
                                )
        except (CalculationError, KeyError, TypeError, ValueError) as exc:
            if execution_result.status == "impossible":
                return VerificationCheck(
                    check_name="Constraint validation",
                    passed=True,
                    details=f"Constraint violation independently confirmed: {exc}",
                )
            return VerificationCheck(
                check_name="Calculation validation",
                passed=False,
                details=f"Independent calculation replay failed: {exc}",
            )

        # Verify proposed numeric value appears consistently if present (skip duration minutes where answer is HHh MMm)
        if (
            execution_result.status == "solved"
            and execution_result.numeric_value is not None
            and (execution_result.unit or "").lower() != "duration"
        ):
            val = execution_result.numeric_value
            if val < 0 and any(
                unit in (execution_result.unit or "").lower()
                for unit in ["apple", "book", "item", "bus", "student", "minute", "hour", "duration"]
            ):
                return VerificationCheck(
                    check_name="Physical quantity plausibility",
                    passed=False,
                    details=f"Negative quantity ({val}) is invalid for unit '{execution_result.unit}'.",
                )
            num_str = str(int(val)) if float(val).is_integer() else str(val)
            is_duration_formatted = (
                (execution_result.unit or "").lower() in {"duration", "time", "hours", "minutes"}
                or "hour" in execution_result.proposed_answer.lower()
                or "minute" in execution_result.proposed_answer.lower()
            )
            if not is_duration_formatted and num_str not in execution_result.proposed_answer:
                return VerificationCheck(
                    check_name="Answer-calculation consistency",
                    passed=False,
                    details=(
                        f"Computed numeric result ({num_str}) does not match proposed answer "
                        f"'{execution_result.proposed_answer}'."
                    ),
                )

        return VerificationCheck(
            check_name="Calculation validation",
            passed=True,
            details="All deterministic calculations were independently re-executed and confirmed.",
        )

    @staticmethod
    def _check_independent_question_validation(
        question: str,
        plan: ExecutionPlan,
        execution_result: ExecutionResult,
    ) -> VerificationCheck | None:
        q_lower = question.lower()

        # Independent ambiguity guard
        if plan.is_ambiguous and execution_result.status == "solved":
            return VerificationCheck(
                check_name="Ambiguity constraint check",
                passed=False,
                details="Planner flagged missing information, yet Executor returned a solved answer.",
            )

        # Independent impossible guard
        if plan.is_impossible and execution_result.status == "solved":
            return VerificationCheck(
                check_name="Contradiction constraint check",
                passed=False,
                details="Planner flagged impossible constraints, yet Executor returned a solved answer.",
            )

        # Independent time-difference cross-check directly from raw question timestamps
        times = _TIME_TOKEN_RE.findall(question)
        if (
            execution_result.status == "solved"
            and len(times) == 2
            and any(k in q_lower for k in ["leaves", "departs", "arrives", "how long", "duration", "journey", "from"])
            and not any(k in q_lower for k in ["available", "busy", "schedule"])
        ):
            try:
                expected = CalculationService.time_difference(
                    times[0],
                    times[1],
                    allow_midnight_crossing=("same day" not in q_lower),
                )
                proposed_lower = execution_result.proposed_answer.lower()
                if execution_result.numeric_value is not None and abs(execution_result.numeric_value - expected["minutes"]) > 0.01:
                    return VerificationCheck(
                        check_name="Independent time validation",
                        passed=False,
                        details=(
                            f"Independent time difference between {times[0]} and {times[1]} is "
                            f"{expected['formatted']} ({expected['minutes']} min), not {execution_result.proposed_answer}."
                        ),
                    )
                if expected["formatted"].lower() not in proposed_lower and str(expected["minutes"]) not in proposed_lower:
                    return VerificationCheck(
                        check_name="Independent time validation",
                        passed=False,
                        details=(
                            f"Proposed answer '{execution_result.proposed_answer}' does not match expected "
                            f"duration '{expected['formatted']}'."
                        ),
                    )
                return VerificationCheck(
                    check_name="Independent time validation",
                    passed=True,
                    details=f"Verified time difference {times[0]} -> {times[1]} = {expected['formatted']}.",
                )
            except CalculationError as exc:
                return VerificationCheck(
                    check_name="Independent time validation",
                    passed=False,
                    details=f"Time boundary validation failed: {exc}",
                )

        # Independent division-by-zero check
        if any(phrase in q_lower for phrase in ["divide by 0", "divided by 0", "divide by zero", "divided by zero"]):
            if execution_result.status != "impossible":
                return VerificationCheck(
                    check_name="Division-by-zero validation",
                    passed=False,
                    details="Division by zero must be rejected as impossible.",
                )
            return VerificationCheck(
                check_name="Division-by-zero validation",
                passed=True,
                details="Division by zero was properly rejected.",
            )

        return None

    def _run_independent_llm_check(
        self,
        question: str,
        execution_result: ExecutionResult,
    ) -> tuple[list[VerificationCheck], str]:
        summary = {
            "status": execution_result.status,
            "proposed_answer": execution_result.proposed_answer,
            "numeric_value": execution_result.numeric_value,
            "unit": execution_result.unit,
            "short_explanation": execution_result.short_explanation,
            "intermediate_results": [
                {"step": item.step, "operation": item.operation, "formatted": item.formatted}
                for item in execution_result.intermediate_results
            ],
            "error_reason": execution_result.error_reason,
        }
        system_prompt, user_prompt = build_verifier_prompt(question=question, execution_summary=summary)
        try:
            raw = self.llm_service.generate_json(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                stage="verifier",
            )
        except LLMResponseError as exc:
            return (
                [
                    VerificationCheck(
                        check_name="Independent semantic verification",
                        passed=False,
                        details=f"Verifier LLM returned malformed JSON: {exc}",
                    )
                ],
                "Retry verification due to malformed verifier output.",
            )

        llm_passed = bool(raw.get("passed", False))
        raw_checks = raw.get("checks") or []
        parsed_checks: list[VerificationCheck] = []
        for item in raw_checks:
            if isinstance(item, dict) and item.get("check_name"):
                parsed_checks.append(
                    VerificationCheck(
                        check_name=str(item["check_name"]),
                        passed=bool(item.get("passed", llm_passed)),
                        details=str(item.get("details") or "Checked semantic alignment."),
                    )
                )
        if not parsed_checks:
            parsed_checks.append(
                VerificationCheck(
                    check_name="Independent semantic verification",
                    passed=llm_passed,
                    details=str(raw.get("feedback") or "Semantic alignment verified."),
                )
            )
        feedback = str(raw.get("feedback") or "")
        return parsed_checks, feedback
