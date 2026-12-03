# Max Profit Optimization

## 1. Project Overview

**Max Profit Optimization** is a Python command-line application that solves the sequential property development optimization problem using **Dynamic Programming (DP)**. Given a total available construction time `n`, it determines the maximum achievable profit and outputs every distinct optimal combination of **Theatres (`T`)**, **Pubs (`P`)**, and **Commercial Parks (`C`)**.

The runtime application uses only the Python Standard Library (zero external runtime dependencies) and includes a comprehensive automated `pytest` test suite.

---

## 2. Problem Statement

You are developing properties over a total time budget of `n` units. You can choose among three types of establishments:

| Code | Establishment   | Construction Time | Earnings / Operational Time Unit | Land Footprint |
| :--- | :-------------- | :---------------- | :------------------------------- | :------------- |
| `T`  | Theatre         | 5 units           | \$1,500                          | 2 x 1          |
| `P`  | Pub             | 4 units           | \$1,000                          | 1 x 1          |
| `C`  | Commercial Park | 10 units          | \$2,000                          | 3 x 1          |

Goal: Choose which properties to construct (and in what sequence) within `n` time units so that total earnings are maximized, and report all unique `(T, P, C)` count combinations that achieve that maximum profit.

---

## 3. Business Rules

1. **Unlimited land**: Land area (`2 x 1`, `1 x 1`, `3 x 1`) does not restrict how many buildings can be built.
2. **Sequential construction**: Only one property can be under construction at any moment.
3. **No parallel builds**: Construction of the next property starts only after the previous one finishes.
4. **Operational earnings**: Once completed at time `t`, a property earns money for every remaining time unit (`n - t`).
5. **Multiple optimal solutions**: If different building combinations achieve the same maximum profit, all distinct combinations must be returned without duplicates.

---

## 4. Mathematical Formula

For a single building $i$ with construction time $c_i$ and earnings per unit $r_i$, completed at time $t_i$:

$$\text{Profit}_i = (n - t_i) \times r_i$$

For a sequence of $m$ buildings $(b_1, b_2, \dots, b_m)$ built one after another starting at time $0$:

$$t_k = \sum_{j=1}^{k} c_{b_j}$$

$$\text{Total Profit} = \sum_{k=1}^{m} (n - t_k) \times r_{b_k}$$

Notice why order matters: completing a higher-earning-per-construction-time building earlier reduces the completion times of high-rate earnings and increases total operational profit. For example, for `n = 10`, building `T` then `P` earns `(10 - 5) * 1500 + (10 - 9) * 1000 = $8,500`, whereas `P` then `T` earns `(10 - 4) * 1000 + (10 - 9) * 1500 = $7,500`.

---

## 5. Algorithm Explanation (Beginner-Friendly for Interviews)

Imagine you have `n` days to build properties and earn rent until day `n`:

1. Instead of guessing every possible sequence of buildings (which explodes exponentially as `n` grows), we break the problem down by **how many days of budget remain**: `0, 1, 2, ..., n`.
2. Ask one simple question for each budget `rem`: *"If I have `rem` days total, what should my **first** building be?"*
3. Suppose we pick building `b` (which takes `c` days):
   - It finishes after `c` days, leaving `rem - c` days of rent.
   - So building `b` alone earns `(rem - c) * earnings_per_unit`.
   - Plus, whatever optimal profit we already computed for the remaining `rem - c` days (`dp[rem - c]`)!
   - Why does `dp[rem - c]` match cleanly? Because shifting the start of the remaining schedule by `c` days still gives each later building the exact same number of remaining operational days until `n`!
4. By solving small budgets `rem = 1, 2, 3, ...` first and saving their best answers in a table `dp`, solving `rem = n` only needs 3 quick lookups (one per building type).
5. To report **all tied optimal solutions** without duplicates, we record all choices that tie for `dp[rem]`, walk back through the optimal choices from `n`, and store each unique `(T, P, C)` count tuple in a Python `set`.

---

## 6. Dynamic Programming Approach

### State Definition
- `dp[rem]` = maximum profit achievable when `rem` total time units are available (`0 <= rem <= n`).
- `best_choices[rem]` = list of building indices whose selection as the first building achieves `dp[rem]`.

### Base Case
- `dp[0] = 0` (and for any `rem <= min(construction_time)`, `dp[rem] = 0`, `best_choices[rem] = []`).

### Transition
For `rem` from `1` to `n` and each building `i` with construction time $c_i$ and earnings rate $r_i$:

If `remaining_after = rem - c_i > 0`:

$$\text{candidate} = (\text{rem} - c_i) \times r_i + dp[\text{rem} - c_i]$$

Then:

$$dp[\text{rem}] = \max\Big(0,\; \max_{i:\; \text{rem} - c_i > 0} \big((\text{rem} - c_i) \times r_i + dp[\text{rem} - c_i]\big)\Big)$$

### Iterative Combination Reconstruction
Instead of copying combination sets at every intermediate DP cell or using deep recursion (which would hit Python's recursion limit for large `n`), `_reconstruct_unique_combinations` collects only the states reachable from `n` along `best_choices`, processes them in ascending order, and deduplicates `(T, P, C)` tuples via a `set`.

---

## 7. Project Architecture

```text
Max Profit/
│
├── main.py                # CLI entry point and formatted result display
├── algorithm.py           # Time-based DP optimizer and profit calculator
├── models.py              # BuildingType, BuildingCombination, OptimizationResult
├── validators.py          # Input and configuration validation
├── tests/
│   ├── conftest.py        # Pytest path setup
│   ├── test_algorithm.py  # Mandatory tests, DP vs brute-force oracle, profit verification
│   ├── test_validation.py # Negative, non-numeric, config, and CLI validation tests
│   └── test_edge_cases.py # Zero/small n, multiple solutions, and large n=10000 tests
│
├── README.md              # Documentation and interview guide
├── requirements.txt       # Test dependency specification
└── .gitignore             # Python cache and environment exclusions
```

---

## 8. Installation Instructions

Requires **Python 3.10+** (tested on Python 3.14).

1. Clone or open the project directory:

```bash
cd "Max Profit"
```

2. (Optional) Create and activate a virtual environment, then install `pytest` to run the test suite:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Note: Running `main.py` directly requires no third-party packages.

---

## 9. Execution Instructions

### Interactive Mode

```bash
python main.py
```

When prompted, enter a non-negative integer for total available time.

### Direct CLI Argument Mode

```bash
python main.py 7
python main.py 8
python main.py 13
```

---

## 10. Example Inputs and Outputs

### Example 1 (`n = 7`)

```text
Enter total available time: 7

========== MAX PROFIT RESULT ==========

Maximum Profit: $3000

Optimal Solutions:

1. T: 1 | P: 0 | C: 0
2. T: 0 | P: 1 | C: 0

=======================================
```

### Example 2 (`n = 8`)

```text
Enter total available time: 8

========== MAX PROFIT RESULT ==========

Maximum Profit: $4500

Optimal Solutions:

1. T: 1 | P: 0 | C: 0

=======================================
```

### Example 3 (`n = 13`)

```text
Enter total available time: 13

========== MAX PROFIT RESULT ==========

Maximum Profit: $16500

Optimal Solutions:

1. T: 2 | P: 0 | C: 0

=======================================
```

---

## 11. Test Execution Instructions

Run the complete automated test suite using `pytest`:

```bash
pytest -v
```

Or via Python module invocation:

```bash
python -m pytest -v
```

---

## 12. Time and Space Complexity

Let $n$ be the total available construction time, $k$ be the number of building types ($k = 3$), and $S$ be the number of distinct optimal combinations across reachable optimal subproblems:

- **DP Table Computation**:
  - **Time Complexity**: $O(n \cdot k)$ — for each time unit $1 \dots n$, we evaluate $k$ building types in constant time. With fixed $k = 3$, this is linear $O(n)$.
  - **Space Complexity**: $O(n)$ for the `dp` array and `best_choices` table (each state stores at most $k$ tied indices).
- **Combination Reconstruction**:
  - **Time & Space Complexity**: Proportional to the number of reachable optimal states and distinct optimal combinations $S$ (typically very small, $O(n + S)$ in practice; worst-case exponential in $n$ only if a custom building catalog creates exponentially many tied optimal count combinations).

---

## 13. Assumptions and Limitations

1. **Strictly Positive Operational Time (`completion_time < n`)**:
   - A building completed at exact time $t = n$ has $n - n = 0$ operational time units and contributes $\$0$ profit.
   - The algorithm requires `completion_time < n` so degenerate zero-profit buildings are not appended (for example, `n = 4` yields `Maximum Profit: $0` with `T: 0 | P: 0 | C: 0`, and `n = 9` yields `T: 1 | P: 0 | C: 0` and `T: 0 | P: 2 | C: 0` without adding an unearning `P` at $t = 9$).
2. **Integer Time Units and Earnings**:
   - `total_time` (`n`) must be a non-negative integer. Fractional time units are rejected by validation.
3. **Unlimited Land & Sequential Construction**:
   - Land dimensions (`2x1`, `1x1`, `3x1`) are modeled as metadata on `BuildingType` and do not constrain solutions, matching the problem specification.
4. **No Idle Gaps Between Buildings**:
   - Because all profitable buildings have positive earnings rates, leaving idle gaps before or between builds can never improve profit and is never needed in optimal schedules.
