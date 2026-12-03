"""Planner Agent: analyzes questions and emits a structured JSON execution plan without solving."""

from __future__ import annotations

from pydantic import ValidationError

from app.prompts.planner_prompt import build_planner_prompt
from app.schemas import ExecutionPlan, PlanStep
from app.services.llm_service import LLMResponseError, LLMService


class PlannerAgent:
    """Stage 1 Agent: converts a natural-language question into a structured ExecutionPlan."""

    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def create_plan(
        self,
        question: str,
        retry_feedback: str | None = None,
    ) -> ExecutionPlan:
        """Generate and validate a structured execution plan for the input question."""
        system_prompt, user_prompt = build_planner_prompt(
            question=question,
            retry_feedback=retry_feedback,
        )
        raw_plan = self.llm_service.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stage="planner",
        )

        # Normalize optional fields before strict Pydantic validation
        steps_raw = raw_plan.get("steps") or []
        if not steps_raw and raw_plan.get("concise_plan"):
            steps_raw = [
                {
                    "step_number": 1,
                    "action": str(raw_plan["concise_plan"]),
                    "operation_hint": "interpret",
                    "inputs": [],
                }
            ]
        normalized_steps = []
        for idx, step in enumerate(steps_raw, start=1):
            if isinstance(step, dict):
                step_copy = dict(step)
                step_copy.setdefault("step_number", idx)
                normalized_steps.append(step_copy)
            elif isinstance(step, str) and step.strip():
                normalized_steps.append({"step_number": idx, "action": step.strip()})

        payload = {
            "problem_type": str(raw_plan.get("problem_type") or "general"),
            "extracted_entities": raw_plan.get("extracted_entities") or {},
            "units": list(raw_plan.get("units") or []),
            "constraints": list(raw_plan.get("constraints") or []),
            "ambiguities_or_missing_info": list(raw_plan.get("ambiguities_or_missing_info") or []),
            "is_ambiguous": bool(raw_plan.get("is_ambiguous", False)),
            "is_impossible": bool(raw_plan.get("is_impossible", False)),
            "concise_plan": str(
                raw_plan.get("concise_plan")
                or "Analyze extracted quantities, apply deterministic operations, and verify constraints."
            ).strip(),
            "steps": normalized_steps or [PlanStep(step_number=1, action="Analyze question parameters.").model_dump()],
        }

        try:
            return ExecutionPlan.model_validate(payload)
        except ValidationError as exc:
            raise LLMResponseError(f"Planner output failed schema validation: {exc}") from exc
