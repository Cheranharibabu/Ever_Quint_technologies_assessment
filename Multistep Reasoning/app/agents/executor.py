"""Executor Agent: executes the Planner's plan using deterministic Python calculations."""

from __future__ import annotations

import re
from typing import Any

from app.prompts.executor_prompt import build_executor_prompt
from app.schemas import (
    CalculationOperation,
    ExecutionPlan,
    ExecutionResult,
    IntermediateResult,
)
from app.services.calculation_service import CalculationError, CalculationService
from app.services.llm_service import LLMResponseError, LLMService

_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)?)\}")


def _resolve_dotted(context: dict[str, Any], path: str) -> Any:
    """Resolve `var` or `var.field` from execution context."""
    parts = path.split(".")
    curr: Any = context
    for part in parts:
        if isinstance(curr, dict) and part in curr:
            curr = curr[part]
        else:
            raise KeyError(path)
    return curr


def _render_template(template: str, context: dict[str, Any]) -> str:
    """Render `{var}` or `{var.field}` placeholders safely from computed context."""

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        try:
            val = _resolve_dotted(context, key)
        except KeyError:
            return match.group(0)
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        return str(val)

    return _PLACEHOLDER_RE.sub(_replace, template).strip()


def _resolve_arg_references(args: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Resolve `$var` and `$var.field` references inside operation arguments."""
    resolved: dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str) and v.startswith("$"):
            resolved[k] = _resolve_dotted(context, v[1:])
        elif isinstance(v, list):
            resolved_list = []
            for item in v:
                if isinstance(item, str) and item.startswith("$"):
                    resolved_list.append(_resolve_dotted(context, item[1:]))
                else:
                    resolved_list.append(item)
            resolved[k] = resolved_list
        else:
            resolved[k] = v
    return resolved


class ExecutorAgent:
    """Stage 2 Agent: translates plans into deterministic Python calculations and explanations."""

    def __init__(self, llm_service: LLMService) -> None:
        self.llm_service = llm_service

    def execute(
        self,
        question: str,
        plan: ExecutionPlan,
        retry_feedback: str | None = None,
    ) -> ExecutionResult:
        """Execute the structured plan using LLM interpretation + Python deterministic math."""
        system_prompt, user_prompt = build_executor_prompt(
            question=question,
            plan=plan.model_dump(),
            retry_feedback=retry_feedback,
        )
        raw_exec = self.llm_service.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            stage="executor",
        )

        raw_status = str(raw_exec.get("status") or "solved").lower().strip()
        if raw_status not in {"solved", "ambiguous", "impossible", "error"}:
            raise LLMResponseError(f"Executor returned unsupported status: {raw_status!r}")

        operations_raw = raw_exec.get("operations") or []
        operations: list[CalculationOperation] = []
        for item in operations_raw:
            if not isinstance(item, dict) or "operation" not in item:
                raise LLMResponseError("Executor operation entry must be an object with 'operation'.")
            operations.append(
                CalculationOperation(
                    operation=str(item["operation"]),
                    args=dict(item.get("args") or {}),
                    description=str(item.get("description") or item["operation"]),
                    store_as=item.get("store_as"),
                )
            )

        context: dict[str, Any] = {}
        intermediates: list[IntermediateResult] = []

        for idx, op in enumerate(operations, start=1):
            try:
                resolved_args = _resolve_arg_references(op.args, context)
                value = CalculationService.execute_operation(
                    operation=op.operation,
                    args=resolved_args,
                    context=context,
                )
            except (CalculationError, KeyError, TypeError, ValueError) as exc:
                reason = str(exc)
                return ExecutionResult(
                    status="impossible",
                    proposed_answer=f"Unable to solve: {reason}",
                    numeric_value=None,
                    unit=raw_exec.get("unit"),
                    short_explanation=f"Calculation failed constraint validation: {reason}",
                    intermediate_results=intermediates,
                    operations_executed=operations,
                    error_reason=reason,
                )

            # Enrich schedule availability outputs for clean formatting
            if op.operation == "check_schedule_availability" and isinstance(value, dict):
                matching = value.get("matching_slots", [])
                req = value.get("required_minutes")
                if value.get("available"):
                    slot_strs = [f"{s['start']}-{s['end']} ({s['minutes']} min)" for s in matching]
                    value["availability_summary"] = f"Yes, available: {', '.join(slot_strs)}"
                    value["availability_explanation"] = (
                        f"Available slot(s) fitting {req} minutes: {', '.join(slot_strs)}."
                    )
                else:
                    value["availability_summary"] = f"No, no {req}-minute slot available"
                    value["availability_explanation"] = (
                        f"After accounting for busy intervals, no free gap meets the {req}-minute requirement."
                    )

            var_name = op.store_as or f"step_{idx}"
            context[var_name] = value
            formatted = value.get("formatted", str(value)) if isinstance(value, dict) else str(value)
            intermediates.append(
                IntermediateResult(
                    step=op.description or f"Step {idx}",
                    operation=op.operation,
                    inputs=resolved_args,
                    result=value,
                    formatted=formatted,
                )
            )

        if raw_status in {"ambiguous", "impossible"}:
            reason = str(
                raw_exec.get("error_reason")
                or raw_exec.get("explanation_template")
                or "Cannot solve due to missing or contradictory information."
            )
            answer_text = _render_template(
                str(raw_exec.get("answer_template") or reason),
                context,
            )
            explanation_text = _render_template(
                str(raw_exec.get("explanation_template") or reason),
                context,
            )
            return ExecutionResult(
                status=raw_status,  # type: ignore[arg-type]
                proposed_answer=answer_text,
                numeric_value=None,
                unit=raw_exec.get("unit"),
                short_explanation=explanation_text,
                intermediate_results=intermediates,
                operations_executed=operations,
                error_reason=reason,
            )

        # Render final proposed answer and explanation from deterministic context
        answer_template = str(raw_exec.get("answer_template") or "")
        explanation_template = str(raw_exec.get("explanation_template") or "")

        result_var = raw_exec.get("result_variable")
        numeric_value: float | None = None
        if result_var and result_var in context:
            res_obj = context[result_var]
            if isinstance(res_obj, (int, float)):
                numeric_value = float(res_obj)
            elif isinstance(res_obj, dict) and isinstance(res_obj.get("minutes"), (int, float)):
                numeric_value = float(res_obj["minutes"])

        proposed_answer = _render_template(answer_template, context)
        if not proposed_answer and result_var and result_var in context:
            val = context[result_var]
            proposed_answer = val.get("formatted", str(val)) if isinstance(val, dict) else str(val)

        short_explanation = _render_template(explanation_template, context)
        if not short_explanation:
            short_explanation = f"Computed result: {proposed_answer}."

        return ExecutionResult(
            status="solved",
            proposed_answer=proposed_answer,
            numeric_value=numeric_value,
            unit=raw_exec.get("unit"),
            short_explanation=short_explanation,
            intermediate_results=intermediates,
            operations_executed=operations,
            error_reason=None,
        )
