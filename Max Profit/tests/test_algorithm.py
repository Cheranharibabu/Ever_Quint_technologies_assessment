"""Unit tests for the core Max Profit Dynamic Programming algorithm."""

from __future__ import annotations

import pytest

from algorithm import calculate_combination_profit, optimize_max_profit
from models import DEFAULT_BUILDINGS, BuildingType


def _combos_as_dicts(result) -> list[dict[str, int]]:
    return [combo.as_dict() for combo in result.solutions]


def _brute_force_oracle(n: int) -> tuple[int, set[tuple[int, int, int]]]:
    """Exhaustive sequence search oracle for small n to validate DP correctness."""
    best_profit = 0
    best_combos: set[tuple[int, int, int]] = {(0, 0, 0)}

    def dfs(elapsed: int, profit: int, counts: tuple[int, int, int]) -> None:
        nonlocal best_profit, best_combos
        if profit > best_profit:
            best_profit = profit
            best_combos = {counts}
        elif profit == best_profit and profit > 0:
            best_combos.add(counts)

        for idx, building in enumerate(DEFAULT_BUILDINGS):
            next_elapsed = elapsed + building.construction_time
            if next_elapsed < n:
                added = (n - next_elapsed) * building.earnings_per_unit
                next_counts = list(counts)
                next_counts[idx] += 1
                dfs(next_elapsed, profit + added, tuple(next_counts))  # type: ignore[arg-type]

    dfs(0, 0, (0, 0, 0))
    return best_profit, best_combos


class TestMandatoryAssignmentCases:
    def test_case_1_time_7(self) -> None:
        result = optimize_max_profit(7)
        assert result.max_profit == 3000
        assert _combos_as_dicts(result) == [
            {"T": 1, "P": 0, "C": 0},
            {"T": 0, "P": 1, "C": 0},
        ]

    def test_case_2_time_8(self) -> None:
        result = optimize_max_profit(8)
        assert result.max_profit == 4500
        assert _combos_as_dicts(result) == [{"T": 1, "P": 0, "C": 0}]

    def test_case_3_time_13(self) -> None:
        result = optimize_max_profit(13)
        assert result.max_profit == 16500
        assert _combos_as_dicts(result) == [{"T": 2, "P": 0, "C": 0}]


class TestAdditionalStandardCases:
    @pytest.mark.parametrize(
        ("total_time", "expected_profit", "expected_solutions"),
        [
            (5, 1000, [{"T": 0, "P": 1, "C": 0}]),
            (9, 6000, [{"T": 1, "P": 0, "C": 0}, {"T": 0, "P": 2, "C": 0}]),
            (10, 8500, [{"T": 1, "P": 1, "C": 0}]),
            (15, 23500, [{"T": 2, "P": 1, "C": 0}]),
        ],
    )
    def test_specific_time_values(
        self,
        total_time: int,
        expected_profit: int,
        expected_solutions: list[dict[str, int]],
    ) -> None:
        result = optimize_max_profit(total_time)
        assert result.max_profit == expected_profit
        assert _combos_as_dicts(result) == expected_solutions

    @pytest.mark.parametrize("n", range(0, 23))
    def test_dp_matches_brute_force_oracle(self, n: int) -> None:
        result = optimize_max_profit(n)
        oracle_profit, oracle_combos = _brute_force_oracle(n)

        assert result.max_profit == oracle_profit
        dp_combos = {
            (c.get("T"), c.get("P"), c.get("C")) for c in result.solutions
        }
        assert dp_combos == oracle_combos
        assert len(result.solutions) == len(dp_combos)

    @pytest.mark.parametrize("n", [7, 8, 9, 10, 13, 15, 25, 50])
    def test_calculate_combination_profit_matches_dp(self, n: int) -> None:
        result = optimize_max_profit(n)
        for combo in result.solutions:
            assert calculate_combination_profit(combo.as_dict(), n) == result.max_profit

    def test_custom_configurable_buildings_deduplicate_permutations(self) -> None:
        # Both A and B have efficiency ratio 100/unit, so (A, B) and (B, A) tie in profit.
        custom_buildings = (
            BuildingType(code="A", name="Alpha", construction_time=2, earnings_per_unit=200),
            BuildingType(code="B", name="Beta", construction_time=4, earnings_per_unit=400),
        )
        result = optimize_max_profit(7, buildings=custom_buildings)
        # Verify no duplicate combinations exist.
        combos = [c.as_dict() for c in result.solutions]
        assert len(combos) == len({tuple(sorted(c.items())) for c in combos})
        for combo in combos:
            assert (
                calculate_combination_profit(combo, 7, buildings=custom_buildings)
                == result.max_profit
            )
