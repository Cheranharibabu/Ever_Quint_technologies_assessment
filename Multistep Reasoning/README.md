# Multi-Step Reasoning Agent with Self-Checking

A modular, production-style Python reasoning system implementing a **three-stage agent pipeline (Planner → Executor → Independent Verifier)** with deterministic Python math/time execution, bounded self-correction retries, FastAPI REST API, CLI, optional Streamlit demo UI, and automated evaluation.

---

## 1. Project Overview

Large Language Models frequently make arithmetic errors, miscalculate clock/midnight time boundaries, fabricate numbers on ambiguous prompts, or ignore contradictory constraints. This project solves those failure modes by separating language interpretation from deterministic Python computation and adding an independent verification + retry loop.

---

## 2. Assignment Objective

Build a production-ready **Multi-Step Reasoning Agent with Self-Checking** capable of solving structured word problems involving:
- Mathematical calculations and multi-step arithmetic
- Time, duration, and midnight-crossing calculations
- Percentage changes and ratios
- Scheduling availability and boundary conditions
- Numerical constraints, ambiguity detection, and contradiction detection

All user-facing outputs expose only the final short answer, a concise explanation, and safe structured metadata (`plan`, `checks`, `retries`)—never raw private chain-of-thought.

---

## 3. Problem Statement

Given an arbitrary natural-language reasoning question:
1. Classify the problem, extract entities/constraints, and produce a structured execution plan without solving the problem prematurely.
2. Execute quantitative steps deterministically in Python rather than trusting LLM mental math.
3. Independently verify both deterministic calculations and semantic/constraint alignment.
4. Automatically retry with verification feedback (up to `MAX_RETRIES`, default `2`) if verification fails.
5. Refuse to fabricate answers on ambiguous questions and return structured failure responses on impossible problems.

---

## 4. Architecture

```mermaid
flowchart LR
    U["User / API / CLI / Streamlit"] --> O["ReasoningOrchestrator"]
    O -->|"1. Question + Feedback"| P["PlannerAgent"]
    P -->|"ExecutionPlan (JSON)"| O
    O -->|"2. Question + Plan + Feedback"| E["ExecutorAgent"]
    E <-->|"Deterministic Math / Time / Constraints"| C["CalculationService"]
    E -->|"ExecutionResult"| O
    O -->|"3. Question + Plan + Result"| V["VerifierAgent"]
    V <-->|"Independent Replay & Cross-Check"| C
    V -->|"VerificationResult"| O
    O -->|"Failed & retries < MAX_RETRIES"| P
    O -->|"Passed or Retries Exhausted"| L["ExecutionLogService (JSONL)"]
    O -->|"SolveResponse JSON"| U
```

---

## 5. Technology Stack

- **Language**: Python 3.11+ (tested on Python 3.14.9)
- **Backend API**: FastAPI + Uvicorn
- **Validation**: Pydantic v2
- **LLM Providers**: Google Gemini REST API, OpenAI REST API (via `httpx`), and deterministic offline `MockLLMProvider`
- **Deterministic Math Engine**: Python `decimal.Decimal` & `ast` safe expression evaluator
- **Testing**: Pytest
- **Environment & Logging**: `python-dotenv`, Python `logging` (with secret masking), structured `.jsonl` logs
- **Demo UI**: Streamlit (optional, decoupled from backend)

---

## 6. Project Folder Structure

```text
Multistep Reasoning/
├── app/
│   ├── __init__.py
│   ├── api.py                        # FastAPI endpoints (/, /health, /solve)
│   ├── config.py                     # Env settings & provider validation
│   ├── main.py                       # Interactive CLI (`python -m app.main`)
│   ├── orchestrator.py               # Lifecycle controller & retry loop
│   ├── schemas.py                    # Pydantic request/response/internal schemas
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── planner.py                # Stage 1: PlannerAgent
│   │   ├── executor.py               # Stage 2: ExecutorAgent
│   │   └── verifier.py               # Stage 3: Independent VerifierAgent
│   ├── prompts/
│   │   ├── __init__.py
│   │   ├── planner_prompt.py         # Planner role, schema, constraints, 4 examples
│   │   ├── executor_prompt.py        # Executor role, ops catalog, 4 examples
│   │   └── verifier_prompt.py        # Verifier role, checks, 4 examples
│   └── services/
│       ├── __init__.py
│       ├── calculation_service.py    # Deterministic math, time, schedule, constraints
│       ├── llm_service.py            # Gemini, OpenAI, and MockLLMProvider
│       └── logging_service.py        # Secret-safe logging & JSONL writer
├── ui/
│   └── streamlit_app.py              # Optional Streamlit demo UI
├── evaluation/
│   ├── __init__.py
│   ├── dataset.py                    # 15 evaluation cases (10 easy + 5 tricky)
│   ├── run_evaluation.py             # Evaluation runner & report generator
│   └── evaluation_report.md          # Generated benchmark report
├── tests/
│   ├── __init__.py
│   ├── test_agents.py
│   ├── test_api_and_cli.py
│   ├── test_audit_scenarios.py
│   ├── test_calculation_service.py
│   ├── test_evaluation.py
│   ├── test_llm_service.py
│   ├── test_orchestrator.py
│   └── test_schemas_and_config.py
├── docs/
│   └── PROMPT_DOCUMENTATION.md       # Prompt engineering design & rationale
├── logs/
│   └── example_runs.jsonl            # Structured evaluation run logs
├── .env.example
├── .gitignore
├── DEVELOPMENT_STATUS.md
├── README.md
└── requirements.txt
```

---

## 7. Planner Explanation

Implemented in [planner.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/agents/planner.py):
- Classifies the problem type (`arithmetic`, `time_duration`, `percentage`, `scheduling`, `multi_step`, `ambiguous`, `impossible`).
- Extracts entities, units, constraints, and missing/ambiguous items.
- Emits an ordered `ExecutionPlan` validated by Pydantic without computing the final answer.

---

## 8. Executor Explanation

Implemented in [executor.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/agents/executor.py) and [calculation_service.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/services/calculation_service.py):
- Translates planned steps into declarative `CalculationOperation` calls (`add`, `subtract`, `multiply`, `divide`, `percentage`, `apply_percentage_change`, `percent_of`, `time_difference`, `add_duration`, `duration_total`, `check_schedule_availability`, `validate_constraints`, `safe_eval_arithmetic`).
- Uses Python `Decimal` and AST-based evaluation to prevent floating-point drift, code injection, division by zero, and negative physical quantities.
- Populates `{var}` templates only after Python finishes computing every intermediate value.

---

## 9. Verifier Explanation

Implemented in [verifier.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/agents/verifier.py):
- **Response Completeness & Privacy Guard**: Confirms non-empty output, resolved templates, and absence of leaked chain-of-thought markers.
- **Deterministic Calculation Replay**: Independently re-executes all operations via `CalculationService` and checks intermediate values for tampering or mismatch.
- **Independent Question-Level Cross-Check**: Directly parses raw timestamps/constraints from the original question to verify time differences, midnight crossings, division-by-zero rejection, ambiguity handling, and impossibility handling.
- **Independent LLM Semantic Check**: Calls `verifier_prompt` to verify unit consistency and explanation alignment.

---

## 10. Retry Mechanism

Implemented in [orchestrator.py](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/orchestrator.py):
- Performs an initial attempt (`retries = 0`) followed by up to `MAX_RETRIES` retries (default `2`, max `3` total attempts).
- On verification failure or malformed LLM JSON output, forwards concise `feedback` back to the Planner and Executor.
- Prevents infinite loops with a strict bounded loop (`range(self.max_retries + 1)`).
- Reports exact retry count in `metadata.retries` and returns `status: "failed"` if all attempts fail or if the problem is inherently ambiguous/impossible.

---

## 11. Prompt Engineering Approach

All prompts live in dedicated modules under [app/prompts/](file:///d:/Ever%20Quint/Multistep%20Reasoning/app/prompts) and include role definitions, strict JSON output schemas, negative constraints (no CoT leakage, no fabricated values), and 4 few-shot examples each. See [PROMPT_DOCUMENTATION.md](file:///d:/Ever%20Quint/Multistep%20Reasoning/docs/PROMPT_DOCUMENTATION.md) for full details.

---

## 12. Installation Steps

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS/Linux
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## 13. Environment Setup

Copy `.env.example` to `.env` and configure your provider:

```bash
cp .env.example .env
```

Example `.env` for offline testing (`mock` mode requires no API key or internet):
```env
LLM_PROVIDER=mock
MAX_RETRIES=2
TEMPERATURE=0.0
LOG_LEVEL=INFO
LOG_FILE=logs/example_runs.jsonl
```

Example `.env` for Google Gemini:
```env
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
MAX_RETRIES=2
TEMPERATURE=0.0
LOG_LEVEL=INFO
```

---

## 14. How to Run the Application

Choose any of the three entrypoints:
- **REST API**: FastAPI server via Uvicorn
- **CLI**: `python -m app.main`
- **Web UI**: `streamlit run ui/streamlit_app.py`

---

## 15. How to Run the API

Start the FastAPI server:
```bash
uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
```

Interactive Swagger docs: `http://127.0.0.1:8000/docs`

Test endpoints with `curl`:
```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/solve \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"Alice has 3 red apples and twice as many green apples as red. How many apples does she have?\"}"
```

---

## 16. How to Run CLI

```bash
python -m app.main
```

Enter questions interactively at the `Question>` prompt and type `exit` or `quit` to leave cleanly.

---

## 17. How to Run Streamlit

```bash
streamlit run ui/streamlit_app.py
```

---

## 18. How to Execute Tests

Run the full automated Pytest suite:
```bash
pytest -v
```

Run the 15-case evaluation benchmark and regenerate `evaluation/evaluation_report.md` and `logs/example_runs.jsonl`:
```bash
python -m evaluation.run_evaluation
```

---

## 19. Example Questions and Outputs

**Request:**
```json
{
  "question": "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?"
}
```

**Response:**
```json
{
  "answer": "9 apples",
  "status": "success",
  "reasoning_visible_to_user": "There are 3 initial apples and 6 additional apples, giving a total of 9 apples.",
  "metadata": {
    "plan": "Identify base quantity, multiply to calculate the second quantity, and sum both for the total.",
    "checks": [
      {
        "check_name": "Response completeness check",
        "passed": true,
        "details": "Final answer and short explanation are non-empty and free of private chain-of-thought."
      },
      {
        "check_name": "Calculation validation",
        "passed": true,
        "details": "All deterministic calculations were independently re-executed and confirmed."
      },
      {
        "check_name": "Semantic and constraint alignment",
        "passed": true,
        "details": "Proposed answer and explanation align with the question constraints."
      }
    ],
    "retries": 0
  }
}
```

---

## 20. Evaluation Results

From [evaluation_report.md](file:///d:/Ever%20Quint/Multistep%20Reasoning/evaluation/evaluation_report.md) (executed in offline `mock` mode):
- **Total Cases**: 15 (10 Easy + 5 Tricky)
- **Passed**: 15 / 15 (**100.00%**)
- **Verification Checks Passed**: 15 / 15 (**100.00%**)
- **Total Retries Used**: 0

---

## 21. Assumptions

- Clock timestamps without AM/PM are treated as 24-hour format (`HH:MM`).
- Time differences where arrival precedes departure (e.g., `22:45` to `06:15`) assume a single overnight midnight crossing unless explicitly constrained to the same day.
- Adjacent schedule intervals sharing an exact boundary (e.g., `09:00-10:00` and `10:00-11:30`) do not overlap.

---

## 22. Limitations

1. **Mock NLU Scope**: Offline `MockLLMProvider` handles common word-problem templates deterministically; open-ended phrasing requires `LLM_PROVIDER=gemini` or `openai`.
2. **Single-Turn Interaction**: Ambiguous questions return a clear `failed` status explaining what information is missing rather than asking follow-up turns.
3. **Algebraic Solver Scope**: Complex simultaneous multi-equation systems would benefit from adding an optional symbolic solver (e.g., SymPy) in `CalculationService`.

---

## 23. Future Improvements

- Add symbolic algebra solving (`sympy`) inside `CalculationService` for multi-variable systems.
- Add multi-turn clarification mode for ambiguous questions.
- Add Prometheus metrics and OpenTelemetry tracing for production observability.
- Support parallel batch `/solve-batch` endpoint for high-throughput evaluation.
