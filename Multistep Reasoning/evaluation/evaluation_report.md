# Evaluation Report — Multi-Step Reasoning Agent with Self-Checking

## Summary Metrics

- **Total Tests**: 15 (10 Easy, 5 Tricky)
- **Passed Tests**: 15
- **Failed Tests**: 0
- **Success Percentage**: 100.00%
- **Verification Checks Passed**: 15/15 (100.00%)
- **Total Retries Used**: 0 (Average: 0.0 per question)
- **Execution Log File**: `logs/example_runs.jsonl`

## Detailed Test Results

| ID | Category | Topic | Expected | Actual Answer | Status | Verification | Retries | Result |
|---|---|---|---|---|---|---|---|---|
| E01 | easy | Basic addition | `success` | 45 | `success` | Passed | 0 | **PASS** |
| E02 | easy | Basic subtraction | `success` | 75 | `success` | Passed | 0 | **PASS** |
| E03 | easy | Multiplication | `success` | 96 | `success` | Passed | 0 | **PASS** |
| E04 | easy | Division | `success` | 12 | `success` | Passed | 0 | **PASS** |
| E05 | easy | Percentage calculation | `success` | $120 | `success` | Passed | 0 | **PASS** |
| E06 | easy | Train departure and arrival time | `success` | 3 hours 35 minutes | `success` | Passed | 0 | **PASS** |
| E07 | easy | Apple quantity problem | `success` | 9 apples | `success` | Passed | 0 | **PASS** |
| E08 | easy | Simple meeting duration | `success` | 1 hour 30 minutes | `success` | Passed | 0 | **PASS** |
| E09 | easy | Total cost calculation | `success` | $15 | `success` | Passed | 0 | **PASS** |
| E10 | easy | Simple numerical constraints | `success` | 5 | `success` | Passed | 0 | **PASS** |
| T01 | tricky | Ambiguous numerical information | `failed` | Insufficient information: Missing discount percentage or amount; Missing tax rate. | `failed` | Passed | 0 | **PASS** |
| T02 | tricky | Multi-step arithmetic | `success` | $30 | `success` | Passed | 0 | **PASS** |
| T03 | tricky | Midnight-crossing time calculation | `success` | 7 hours 30 minutes | `success` | Passed | 0 | **PASS** |
| T04 | tricky | Scheduling boundary conditions | `success` | Yes, available: 11:30-12:00 (30 min) | `success` | Passed | 0 | **PASS** |
| T05 | tricky | Impossible or contradictory constraints | `failed` | Impossible problem: Current item count (15) already exceeds maximum capacity (10). | `failed` | Passed | 0 | **PASS** |

## Per-Case JSON Records

### E01: Basic addition (Easy)
- **Question**: Liam has 18 stickers and receives 27 more stickers. How many stickers does he have altogether?
- **Expected Behavior**: Return 45 via deterministic addition (18 + 27).
- **Test Status**: PASS

```json
{
  "answer": "45",
  "status": "success",
  "reasoning_visible_to_user": "Applying add to 18 and 27 gives 45.",
  "metadata": {
    "plan": "Extract numerical inputs for binary calculation and execute deterministic arithmetic steps.",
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

### E02: Basic subtraction (Easy)
- **Question**: A warehouse has 120 laptops and ships 45 laptops. How many laptops are left?
- **Expected Behavior**: Return 75 via deterministic subtraction (120 - 45).
- **Test Status**: PASS

```json
{
  "answer": "75",
  "status": "success",
  "reasoning_visible_to_user": "Applying subtract to 120 and 45 gives 75.",
  "metadata": {
    "plan": "Extract numerical inputs for binary calculation and execute deterministic arithmetic steps.",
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

### E03: Multiplication (Easy)
- **Question**: A baker packs 8 boxes with 12 muffins in each box. How many muffins are there in total?
- **Expected Behavior**: Return 96 via deterministic multiplication (8 * 12).
- **Test Status**: PASS

```json
{
  "answer": "96",
  "status": "success",
  "reasoning_visible_to_user": "Applying multiply to 8 and 12 gives 96.",
  "metadata": {
    "plan": "Extract numerical inputs for binary calculation and execute deterministic arithmetic steps.",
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

### E04: Division (Easy)
- **Question**: If 144 candies are split equally among 12 children, how many candies does each child receive?
- **Expected Behavior**: Return 12 via deterministic division (144 / 12).
- **Test Status**: PASS

```json
{
  "answer": "12",
  "status": "success",
  "reasoning_visible_to_user": "Applying divide to 144 and 12 gives 12.",
  "metadata": {
    "plan": "Extract numerical inputs for binary calculation and execute deterministic arithmetic steps.",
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

### E05: Percentage calculation (Easy)
- **Question**: A store offers a 20% discount on a $150 jacket. What is the final price?
- **Expected Behavior**: Compute 20% discount ($30) and subtract from $150 to get $120.
- **Test Status**: PASS

```json
{
  "answer": "$120",
  "status": "success",
  "reasoning_visible_to_user": "A 20% discount on $150 is $30, resulting in $120.",
  "metadata": {
    "plan": "Extract numerical inputs for percent_change calculation and execute deterministic arithmetic steps.",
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

### E06: Train departure and arrival time (Easy)
- **Question**: If a train leaves at 14:30 and arrives at 18:05, how long is the journey?
- **Expected Behavior**: Compute elapsed duration between 14:30 and 18:05 as 3 hours 35 minutes.
- **Test Status**: PASS

```json
{
  "answer": "3 hours 35 minutes",
  "status": "success",
  "reasoning_visible_to_user": "From 14:30 to 18:05 is 215 minutes (3 hours 35 minutes).",
  "metadata": {
    "plan": "Identify start and end times, compute elapsed minutes deterministically, and format in hours and minutes.",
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
        "check_name": "Independent time validation",
        "passed": true,
        "details": "Verified time difference 14:30 -> 18:05 = 3 hours 35 minutes."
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

### E07: Apple quantity problem (Easy)
- **Question**: Alice has 3 red apples and twice as many green apples as red. How many apples does she have?
- **Expected Behavior**: Compute 3 * 2 = 6 green apples, then 3 + 6 = 9 apples.
- **Test Status**: PASS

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

### E08: Simple meeting duration (Easy)
- **Question**: A team meeting runs from 09:15 to 10:45. How long is the meeting?
- **Expected Behavior**: Compute elapsed meeting duration as 1 hour 30 minutes (90 minutes).
- **Test Status**: PASS

```json
{
  "answer": "1 hour 30 minutes",
  "status": "success",
  "reasoning_visible_to_user": "From 09:15 to 10:45 is 90 minutes (1 hour 30 minutes).",
  "metadata": {
    "plan": "Identify start and end times, compute elapsed minutes deterministically, and format in hours and minutes.",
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
        "check_name": "Independent time validation",
        "passed": true,
        "details": "Verified time difference 09:15 -> 10:45 = 1 hour 30 minutes."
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

### E09: Total cost calculation (Easy)
- **Question**: Noah buys 3 notebooks at $4 each and 2 pens at $1.5 each. What is the total cost?
- **Expected Behavior**: Compute 3*4 + 2*1.5 = $15.
- **Test Status**: PASS

```json
{
  "answer": "$15",
  "status": "success",
  "reasoning_visible_to_user": "Summing the line-item costs yields a total of $15.",
  "metadata": {
    "plan": "Extract numerical inputs for total_cost calculation and execute deterministic arithmetic steps.",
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

### E10: Simple numerical constraints (Easy)
- **Question**: 50 students are going on a field trip and each bus holds at most 12 students. How many buses are needed?
- **Expected Behavior**: Compute ceiling division ceil(50 / 12) = 5 buses.
- **Test Status**: PASS

```json
{
  "answer": "5",
  "status": "success",
  "reasoning_visible_to_user": "To accommodate 50 with capacity 12 each, 5 full units are required.",
  "metadata": {
    "plan": "Extract numerical inputs for ceiling_division calculation and execute deterministic arithmetic steps.",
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

### T01: Ambiguous numerical information (Tricky)
- **Question**: A shirt costs $40 after an unspecified discount, plus tax. What was the original price?
- **Expected Behavior**: Detect missing discount and tax rates without inventing numbers; return failed.
- **Test Status**: PASS

```json
{
  "answer": "Insufficient information: Missing discount percentage or amount; Missing tax rate.",
  "status": "failed",
  "reasoning_visible_to_user": "Cannot determine a unique answer without guessing missing details (Missing discount percentage or amount; Missing tax rate).",
  "metadata": {
    "plan": "Identify missing information in the question and report ambiguity instead of guessing.",
    "checks": [
      {
        "check_name": "Response completeness check",
        "passed": true,
        "details": "Final answer and short explanation are non-empty and free of private chain-of-thought."
      },
      {
        "check_name": "Calculation validation",
        "passed": true,
        "details": "No arithmetic operations executed because problem was flagged as ambiguous."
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

### T02: Multi-step arithmetic (Tricky)
- **Question**: Maya starts with $100, spends $25 on lunch, and buys 3 books at $15 each. How much money does she have left?
- **Expected Behavior**: Compute 100 - (25 + 3*15) = $30.
- **Test Status**: PASS

```json
{
  "answer": "$30",
  "status": "success",
  "reasoning_visible_to_user": "Total spent is $70, leaving $30 from $100.",
  "metadata": {
    "plan": "Extract numerical inputs for multi_step_budget_mixed calculation and execute deterministic arithmetic steps.",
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

### T03: Midnight-crossing time calculation (Tricky)
- **Question**: A night train leaves at 22:45 and arrives the next morning at 06:15. How long is the journey?
- **Expected Behavior**: Handle midnight rollover from 22:45 to 06:15 -> 7 hours 30 minutes.
- **Test Status**: PASS

```json
{
  "answer": "7 hours 30 minutes",
  "status": "success",
  "reasoning_visible_to_user": "From 22:45 to 06:15 is 450 minutes (7 hours 30 minutes).",
  "metadata": {
    "plan": "Identify start and end times, compute elapsed minutes deterministically, and format in hours and minutes.",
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
        "check_name": "Independent time validation",
        "passed": true,
        "details": "Verified time difference 22:45 -> 06:15 = 7 hours 30 minutes."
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

### T04: Scheduling boundary conditions (Tricky)
- **Question**: I am free from 09:00 to 12:00 except for busy meetings at 09:00 to 10:00 and 10:00 to 11:30. Can a 30-minute meeting fit in my schedule?
- **Expected Behavior**: Handle back-to-back boundary (10:00==10:00) and exact 30-minute slot 11:30-12:00.
- **Test Status**: PASS

```json
{
  "answer": "Yes, available: 11:30-12:00 (30 min)",
  "status": "success",
  "reasoning_visible_to_user": "Available slot(s) fitting 30 minutes: 11:30-12:00 (30 min).",
  "metadata": {
    "plan": "Merge busy intervals within the availability window, compute free gaps, and check if the requested duration fits.",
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

### T05: Impossible or contradictory constraints (Tricky)
- **Question**: A box holds at most 10 items, and it currently contains 12 red balls and 3 blue balls. How many more balls can fit?
- **Expected Behavior**: Detect capacity contradiction (15 > 10) and return appropriate failure.
- **Test Status**: PASS

```json
{
  "answer": "Impossible problem: Current item count (15) already exceeds maximum capacity (10).",
  "status": "failed",
  "reasoning_visible_to_user": "Current item count (15) already exceeds maximum capacity (10).",
  "metadata": {
    "plan": "Validate the problem constraints and report the logical or physical contradiction.",
    "checks": [
      {
        "check_name": "Response completeness check",
        "passed": true,
        "details": "Final answer and short explanation are non-empty and free of private chain-of-thought."
      },
      {
        "check_name": "Calculation validation",
        "passed": true,
        "details": "No arithmetic operations executed because problem was flagged as impossible."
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

## Known Limitations

1. **Mock Provider NLU Coverage**: The offline `MockLLMProvider` uses deterministic pattern rules optimized for common word-problem structures; arbitrary novel phrasings rely on live LLM providers (`gemini` or `openai`).
2. **Implicit World Knowledge**: Questions omitting unit conversions or external facts not stated in the prompt require explicit clarification or live LLM interpretation.
3. **Single-Turn Scope**: The agent solves self-contained questions in one API call without multi-turn user clarification.
