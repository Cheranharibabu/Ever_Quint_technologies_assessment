"""Dynamic Programming algorithm for the Max Profit optimization problem."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from models import (
    DEFAULT_BUILDINGS,
    BuildingCombination,
    BuildingType,
    OptimizationResult,
)
from validators import ValidationError, validate_buildings, validate_total_time


def optimize_max_profit(
    total_time: object,
    buildings: Sequence[BuildingType] = DEFAULT_BUILDINGS,
) -> OptimizationResult:
    """Find the maximum achievable profit and all distinct optimal combinations.

    Uses a bottom-up time-based Dynamic Programming approach over remaining
    available time `rem` from 0 to `n`:
        dp[rem] = max(
            (rem - c_i) * r_i + dp[rem - c_i]
            for building i where rem - c_i > 0
        )

    A building is only scheduled if it completes strictly before the end of the
    horizon (`rem - c_i > 0`), because a building completed at `t = n` has zero
    operational time and contributes $0 profit.
    """
    n = validate_total_time(total_time)
    catalog = validate_buildings(buildings)
    num_buildings = len(catalog)
    zero_tuple = (0,) * num_buildings

    if n == 0 or all(b.construction_time >= n or b.earnings_per_unit == 0 for b in catalog):
        zero_combo = BuildingCombination(
            tuple((building.code, 0) for building in catalog)
        )
        return OptimizationResult(total_time=n, max_profit=0, solutions=(zero_combo,))

    # dp[rem] stores the maximum profit achievable with `rem` time units available.
    dp: list[int] = [0] * (n + 1)
    # best_choices[rem] stores all building indices that start an optimal schedule at `rem`.
    best_choices: list[list[int]] = [[] for _ in range(n + 1)]

    for rem in range(1, n + 1):
        best_profit = 0
        choices: list[int] = []

        for idx, building in enumerate(catalog):
            remaining_after = rem - building.construction_time
            if remaining_after <= 0 or building.earnings_per_unit == 0:
                continue

            candidate_profit = (
                remaining_after * building.earnings_per_unit + dp[remaining_after]
            )
            if candidate_profit > best_profit:
                best_profit = candidate_profit
                choices = [idx]
            elif candidate_profit == best_profit and best_profit > 0:
                choices.append(idx)

        dp[rem] = best_profit
        best_choices[rem] = choices

    unique_count_tuples = _reconstruct_unique_combinations(
        target_time=n,
        catalog=catalog,
        best_choices=best_choices,
        zero_tuple=zero_tuple,
    )

    # Sort descending so primary building types (e.g. T before P before C) appear first.
    sorted_tuples = sorted(unique_count_tuples, reverse=True)
    solutions = tuple(
        BuildingCombination(
            tuple((catalog[idx].code, counts[idx]) for idx in range(num_buildings))
        )
        for counts in sorted_tuples
    )

    return OptimizationResult(
        total_time=n,
        max_profit=dp[n],
        solutions=solutions,
    )


def _reconstruct_unique_combinations(
    target_time: int,
    catalog: Sequence[BuildingType],
    best_choices: list[list[int]],
    zero_tuple: tuple[int, ...],
) -> set[tuple[int, ...]]:
    """Iteratively reconstruct all distinct optimal count tuples from the DP table.

    Uses iterative DAG traversal (rather than recursion) so large `total_time`
    values do not hit Python's recursion depth limit.
    """
    visited: set[int] = {target_time}
    stack: list[int] = [target_time]

    while stack:
        state = stack.pop()
        for idx in best_choices[state]:
            next_state = state - catalog[idx].construction_time
            if next_state not in visited:
                visited.add(next_state)
                stack.append(next_state)

    combos_by_state: dict[int, set[tuple[int, ...]]] = {}
    for state in sorted(visited):
        if not best_choices[state]:
            combos_by_state[state] = {zero_tuple}
            continue

        state_combos: set[tuple[int, ...]] = set()
        for idx in best_choices[state]:
            next_state = state - catalog[idx].construction_time
            for sub_combo in combos_by_state[next_state]:
                updated = list(sub_combo)
                updated[idx] += 1
                state_combos.add(tuple(updated))
        combos_by_state[state] = state_combos

    return combos_by_state[target_time]


def calculate_combination_profit(
    counts: Mapping[str, int] | Sequence[int],
    total_time: object,
    buildings: Sequence[BuildingType] = DEFAULT_BUILDINGS,
) -> int:
    """Calculate the maximum profit achievable by a specific building-count combination.

    Orders the selected buildings by Smith's rule (descending earnings per unit of
    construction time) so sequential construction maximizes total operational profit.
    """
    n = validate_total_time(total_time)
    catalog = validate_buildings(buildings)
    normalized_counts = _normalize_counts(counts, catalog)

    # Smith's rule: higher earnings_per_unit / construction_time goes earlier.
    ordered_schedule: list[tuple[BuildingType, int]] = sorted(
        (
            (catalog[idx], normalized_counts[idx])
            for idx in range(len(catalog))
            if normalized_counts[idx] > 0
        ),
        key=lambda item: item[0].efficiency_ratio,
        reverse=True,
    )

    elapsed_time = 0
    total_profit = 0
    for building, count in ordered_schedule:
        for _ in range(count):
            elapsed_time += building.construction_time
            if elapsed_time > n:
                raise ValidationError(
                    "Total construction time of combination exceeds available time."
                )
            total_profit += (n - elapsed_time) * building.earnings_per_unit

    return total_profit


def _normalize_counts(
    counts: Mapping[str, int] | Sequence[int],
    catalog: tuple[BuildingType, ...],
) -> tuple[int, ...]:
    """Validate and normalize combination counts into a tuple aligned with catalog."""
    if isinstance(counts, Mapping):
        valid_codes = {b.code for b in catalog}
        unknown_codes = set(counts.keys()) - valid_codes
        if unknown_codes:
            raise ValidationError(
                f"Unknown building code(s): {', '.join(sorted(unknown_codes))}."
            )
        raw_values = [counts.get(b.code, 0) for b in catalog]
    elif isinstance(counts, Sequence) and not isinstance(counts, (str, bytes)):
        if len(counts) != len(catalog):
            raise ValidationError(
                f"Expected {len(catalog)} building counts, got {len(counts)}."
            )
        raw_values = list(counts)
    else:
        raise ValidationError("Combination counts must be a mapping or sequence of integers.")

    normalized: list[int] = []
    for value in raw_values:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValidationError("Building counts must be non-negative integers.")
        normalized.append(value)

    return tuple(normalized)
