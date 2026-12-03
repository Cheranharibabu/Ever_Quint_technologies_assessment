# Prompt Engineering Documentation

This document explains the design rationale, operational mechanics, failure modes, and iterative improvements behind the three modular prompt templates in `app/prompts/`:

1. [planner_prompt.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/prompts/planner_prompt.py)
2. [executor_prompt.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/prompts/executor_prompt.py)
3. [verifier_prompt.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/prompts/verifier_prompt.py)

---

## 1. Planner Prompt (`planner_prompt.py`)

### Why It Was Designed
Single-pass prompts often mix entity extraction, arithmetic calculation, and final formatting together, which causes LLMs to jump to premature guesses on tricky or underspecified word problems. Separating planning into `PlannerAgent` forces explicit problem classification, variable extraction, ambiguity detection, and constraint identification **before** any numbers are computed.

### How It Works
- **Role & Schema Enforcement**: Instructs the LLM to return a strict JSON object conforming to `ExecutionPlan` (`problem_type`, `extracted_entities`, `units`, `constraints`, `ambiguities_or_missing_info`, `is_ambiguous`, `is_impossible`, `concise_plan`, `steps`).
- **Four Few-Shot Examples**: Demonstrates `time_duration` (train journey), `multi_step` (Alice's apples), `ambiguous` (missing discount & tax), and `impossible` (capacity exceeded).
- **Retry Feedback Injection**: `build_planner_prompt(question, retry_feedback)` injects `previous_verification_feedback` only when a retry occurs so the Planner can correct misclassified constraints or missed entities.

### Problems It Solves
- Prevents the Planner from prematurely solving or hallucinating answers.
- Explicitly catches missing inputs (`is_ambiguous=true`) and contradictory constraints (`is_impossible=true`) at Stage 1.
- Produces a short, user-safe `concise_plan` for `metadata.plan` without exposing private chain-of-thought.

### What Did Not Work Well
- Early free-form plan prompts sometimes returned prose bullet lists or leaked intermediate answers into `concise_plan`. Adding strict JSON schema instructions and explicitly forbidding calculations inside the Planner eliminated answer leakage.

### Potential Improvements
- Add domain-specific few-shot examples for weighted averages, unit conversions (km/h to m/s), and multi-person scheduling intersections.

---

## 2. Executor Prompt (`executor_prompt.py`)

### Why It Was Designed
LLMs are unreliable at multi-step arithmetic, decimal precision, percentage rounding, and midnight-crossing time math when performing calculations in text tokens. Instead of asking the LLM to compute the answer directly, `executor_prompt.py` instructs the LLM to emit **declarative `CalculationOperation` specs** executed deterministically by `CalculationService` in Python.

### How It Works
- **Operation Catalog**: Documents all supported `CalculationService` operations (`add`, `subtract`, `multiply`, `divide`, `sum_values`, `percentage`, `apply_percentage_change`, `percent_of`, `time_difference`, `add_duration`, `duration_total`, `check_schedule_availability`, `validate_constraints`, `safe_eval_arithmetic`).
- **Variable Chaining (`$var`)**: Allows multi-step dependencies where later operations reference earlier `store_as` variables (e.g., `"b": "$green_apples"`).
- **Template Rendering (`{var}`)**: Separates deterministic Python computation from natural-language phrasing by rendering `{var}` and `{var.field}` placeholders after `CalculationService` completes.

### Problems It Solves
- Eliminates LLM mental-math hallucinations and floating-point drift (via Python `Decimal`).
- Enforces division-by-zero and negative-quantity guards at execution time.
- Preserves traceable `IntermediateResult` records for independent verification.

### What Did Not Work Well
- Allowing the LLM to output both raw numbers and Python expressions in free text led to mismatches between the computed value and the explanation text. Parameterized `answer_template` and `explanation_template` placeholders guarantee that rendered text always reflects the exact Python-computed values.

### Potential Improvements
- Support conditional branching operations (`if/else` thresholds) and multi-currency / unit-conversion primitives inside `CalculationService`.

---

## 3. Verifier Prompt (`verifier_prompt.py`)

### Why It Was Designed
Asking the same model "Are you sure your answer is right?" suffers from sycophancy and confirmation bias. The Verifier stage is therefore **hybrid and independent**: deterministic Python checks run first (structural/privacy guard, full calculation replay, raw-question time/boundary cross-checks), followed by an independent semantic LLM review using `verifier_prompt.py`.

### How It Works
- **Focused Input**: Receives only the original `question` and the summarized `execution_result` (proposed answer, short explanation, intermediate results, error reason) rather than the Executor's internal scratchpad.
- **Explicit Failure Criteria**: Instructs the Verifier to fail if numbers contradict the question, missing data was guessed, impossible constraints were treated as solvable, units are wrong, or chain-of-thought markers leaked.
- **Actionable Feedback**: Requires concise `feedback` explaining *what* failed so the Orchestrator can guide the next retry.

### Problems It Solves
- Catches fabricated assumptions on ambiguous questions (e.g., assuming a 20% discount when none was stated).
- Detects unit mismatches and semantic contradictions between the proposed answer and explanation.
- Prevents infinite retry loops by returning concrete correction instructions.

### What Did Not Work Well
- Broad, open-ended verification prompts produced vague feedback like "check your math," which did not help the retry attempt converge. Examples 2 and 3 in `verifier_prompt.py` model concrete, specific correction guidance (e.g., *"09:45 + 50 minutes = 10:35, not 10:45"*).

### Potential Improvements
- Add adversarial counterfactual checks (e.g., verifying units via dimensional analysis and testing edge-case boundary rounding).

---

## 4. Live Provider & Audit Verification Notes

- Verified live structured JSON output across all three prompts using Google Gemini (`gemini-3.5-flash-lite`) on multi-step arithmetic, midnight-crossing time calculation, ambiguous pricing, and division-by-zero handling.
- Confirmed `PlannerAgent` never leaks final computed answers and `VerifierAgent` independently pairs Python deterministic replay (`CalculationService`) + answer-consistency checks with semantic LLM verification.
