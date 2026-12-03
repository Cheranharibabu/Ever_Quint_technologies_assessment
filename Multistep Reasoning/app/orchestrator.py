"""Orchestrator controlling the Planner -> Executor -> Verifier lifecycle and retry loop."""

from __future__ import annotations

from app.agents.executor import ExecutorAgent
from app.agents.planner import PlannerAgent
from app.agents.verifier import VerifierAgent
from app.config import ConfigurationError, Settings, get_settings
from app.schemas import ResponseMetadata, SolveResponse, VerificationCheck
from app.services.llm_service import (
    LLMAuthError,
    LLMResponseError,
    LLMService,
    LLMServiceError,
)
from app.services.logging_service import ExecutionLogService


class ReasoningOrchestrator:
    """Coordinates planning, deterministic execution, independent verification, and bounded retries."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_service: LLMService | None = None,
        planner: PlannerAgent | None = None,
        executor: ExecutorAgent | None = None,
        verifier: VerifierAgent | None = None,
        log_service: ExecutionLogService | None = None,
        enable_logging: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_retries = self.settings.max_retries
        self.enable_logging = enable_logging

        self._llm_service = llm_service
        self._planner = planner
        self._executor = executor
        self._verifier = verifier
        self.log_service = log_service or ExecutionLogService(
            log_file=self.settings.log_file,
            log_level=self.settings.log_level,
        )

    def _ensure_agents(self) -> tuple[PlannerAgent, ExecutorAgent, VerifierAgent]:
        if self._llm_service is None:
            self._llm_service = LLMService(self.settings)
        if self._planner is None:
            self._planner = PlannerAgent(self._llm_service)
        if self._executor is None:
            self._executor = ExecutorAgent(self._llm_service)
        if self._verifier is None:
            self._verifier = VerifierAgent(self._llm_service)
        return self._planner, self._executor, self._verifier

    def _finalize(self, question: str, response: SolveResponse) -> SolveResponse:
        if self.enable_logging:
            self.log_service.log_run(
                question=question,
                response=response,
                provider=self.settings.llm_provider,
            )
        return response

    def solve(self, question: str) -> SolveResponse:
        """Solve a user question through Planner -> Executor -> Verifier with bounded retries."""
        if not isinstance(question, str) or not question.strip():
            return self._finalize(
                question=str(question or ""),
                response=SolveResponse(
                    answer="Invalid input: question cannot be empty.",
                    status="failed",
                    reasoning_visible_to_user="Please provide a non-empty question to solve.",
                    metadata=ResponseMetadata(
                        plan="Input validation failed.",
                        checks=[
                            VerificationCheck(
                                check_name="Input validation",
                                passed=False,
                                details="Question was empty or whitespace only.",
                            )
                        ],
                        retries=0,
                    ),
                ),
            )

        cleaned_question = question.strip()
        if len(cleaned_question) > 4000:
            return self._finalize(
                question=cleaned_question[:120] + "...",
                response=SolveResponse(
                    answer="Invalid input: question exceeds maximum length (4000 characters).",
                    status="failed",
                    reasoning_visible_to_user="Please shorten the question to 4000 characters or fewer.",
                    metadata=ResponseMetadata(
                        plan="Input validation failed.",
                        checks=[
                            VerificationCheck(
                                check_name="Input validation",
                                passed=False,
                                details="Question exceeded 4000 character limit.",
                            )
                        ],
                        retries=0,
                    ),
                ),
            )

        try:
            planner, executor, verifier = self._ensure_agents()
        except ConfigurationError as exc:
            return self._finalize(
                question=cleaned_question,
                response=SolveResponse(
                    answer="Configuration error: LLM provider is not properly configured.",
                    status="failed",
                    reasoning_visible_to_user=str(exc),
                    metadata=ResponseMetadata(
                        plan="Provider configuration check failed.",
                        checks=[
                            VerificationCheck(
                                check_name="Provider configuration",
                                passed=False,
                                details=str(exc),
                            )
                        ],
                        retries=0,
                    ),
                ),
            )

        feedback: str | None = None
        last_plan_text = "Plan generation did not complete."
        last_checks: list[VerificationCheck] = []

        for attempt in range(self.max_retries + 1):
            try:
                plan = planner.create_plan(cleaned_question, retry_feedback=feedback)
                last_plan_text = plan.concise_plan

                exec_result = executor.execute(
                    cleaned_question,
                    plan=plan,
                    retry_feedback=feedback,
                )
                verification = verifier.verify(
                    cleaned_question,
                    plan=plan,
                    execution_result=exec_result,
                )
                last_checks = verification.checks

                if verification.passed:
                    if exec_result.status in {"ambiguous", "impossible"}:
                        return self._finalize(
                            question=cleaned_question,
                            response=SolveResponse(
                                answer=exec_result.proposed_answer,
                                status="failed",
                                reasoning_visible_to_user=exec_result.short_explanation,
                                metadata=ResponseMetadata(
                                    plan=plan.concise_plan,
                                    checks=verification.checks,
                                    retries=attempt,
                                ),
                            ),
                        )

                    return self._finalize(
                        question=cleaned_question,
                        response=SolveResponse(
                            answer=exec_result.proposed_answer,
                            status="success",
                            reasoning_visible_to_user=exec_result.short_explanation,
                            metadata=ResponseMetadata(
                                plan=plan.concise_plan,
                                checks=verification.checks,
                                retries=attempt,
                            ),
                        ),
                    )

                # Verification failed — prepare feedback for next retry
                feedback = (
                    verification.feedback
                    or "Verification failed; recalculate deterministically and verify all constraints."
                )

            except LLMAuthError as exc:
                return self._finalize(
                    question=cleaned_question,
                    response=SolveResponse(
                        answer="Authentication error with the configured LLM provider.",
                        status="failed",
                        reasoning_visible_to_user=str(exc),
                        metadata=ResponseMetadata(
                            plan=last_plan_text,
                            checks=[
                                VerificationCheck(
                                    check_name="LLM authentication",
                                    passed=False,
                                    details=str(exc),
                                )
                            ],
                            retries=attempt,
                        ),
                    ),
                )
            except (LLMResponseError, LLMServiceError) as exc:
                feedback = f"Provider response error: {exc}"
                last_checks = [
                    VerificationCheck(
                        check_name="LLM response validation",
                        passed=False,
                        details=str(exc),
                    )
                ]
            except Exception as exc:  # noqa: BLE001 - guarantee graceful error containment
                feedback = f"Unexpected execution error: {exc}"
                last_checks = [
                    VerificationCheck(
                        check_name="Execution safety check",
                        passed=False,
                        details=str(exc),
                    )
                ]

        return self._finalize(
            question=cleaned_question,
            response=SolveResponse(
                answer="Unable to produce a verified answer after maximum retries.",
                status="failed",
                reasoning_visible_to_user=feedback or "Verification failed across all allowed attempts.",
                metadata=ResponseMetadata(
                    plan=last_plan_text,
                    checks=last_checks,
                    retries=self.max_retries,
                ),
            ),
        )
