"""Pydantic schemas for external API contracts and internal agent stages."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SolveRequest(BaseModel):
    """Input payload for solving a reasoning question."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="The word problem or reasoning question to solve.",
    )

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace only.")
        return cleaned


class VerificationCheck(BaseModel):
    """Single validation check produced by the Verifier stage."""

    check_name: str = Field(..., min_length=1)
    passed: bool
    details: str = Field(..., min_length=1)


class ResponseMetadata(BaseModel):
    """Concise internal execution summary safe to return to the caller."""

    plan: str = Field(..., description="Concise internal execution plan.")
    checks: list[VerificationCheck] = Field(default_factory=list)
    retries: int = Field(default=0, ge=0)


class SolveResponse(BaseModel):
    """Required final JSON response schema returned by API, CLI, and Orchestrator."""

    answer: str
    status: Literal["success", "failed"]
    reasoning_visible_to_user: str
    metadata: ResponseMetadata


class PlanStep(BaseModel):
    """One structured step in the Planner output."""

    step_number: int = Field(..., ge=1)
    action: str = Field(..., min_length=1)
    operation_hint: str | None = None
    inputs: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    """Structured output produced by the Planner Agent (never contains final answer)."""

    problem_type: str = Field(
        default="general",
        description="Category such as arithmetic, time_duration, percentage, scheduling, constraint, ambiguous, impossible.",
    )
    extracted_entities: dict[str, Any] = Field(default_factory=dict)
    units: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    ambiguities_or_missing_info: list[str] = Field(default_factory=list)
    is_ambiguous: bool = False
    is_impossible: bool = False
    concise_plan: str = Field(..., min_length=1)
    steps: list[PlanStep] = Field(default_factory=list)


class CalculationOperation(BaseModel):
    """Deterministic calculation operation to be executed by CalculationService."""

    operation: str = Field(..., min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    description: str = ""
    store_as: str | None = None


class IntermediateResult(BaseModel):
    """Traceable intermediate calculation output."""

    step: str
    operation: str
    inputs: dict[str, Any] = Field(default_factory=dict)
    result: Any
    formatted: str


class ExecutionResult(BaseModel):
    """Structured output produced by the Executor Agent."""

    status: Literal["solved", "ambiguous", "impossible", "error"]
    proposed_answer: str
    numeric_value: float | None = None
    unit: str | None = None
    short_explanation: str
    intermediate_results: list[IntermediateResult] = Field(default_factory=list)
    operations_executed: list[CalculationOperation] = Field(default_factory=list)
    error_reason: str | None = None


class VerificationResult(BaseModel):
    """Structured verification report produced by the Verifier Agent."""

    passed: bool
    checks: list[VerificationCheck] = Field(default_factory=list)
    feedback: str = ""
    verified_answer: str | None = None
