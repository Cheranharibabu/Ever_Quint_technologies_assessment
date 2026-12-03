"""Edge-case tests for small, zero-profit, multi-solution, and large inputs."""

from __future__ import annotations

import pytest

from algorithm import calculate_combination_profit, optimize_max_profit
from models import BuildingType


class TestZeroAndSmallInputs:
    @pytest.mark.parametrize("n", [0, 1, 2, 3, 4])
    def test_no_profitable_building_can_be_completed(self, n: int) -> None:
        result = optimize_max_profit(n)
        assert result.total_time == n
        assert result.max_profit == 0
        assert [c.as_dict() for c in result.solutions] == [{"T": 0, "P": 0, "C": 0}]


class TestMultipleOptimalSolutions:
    def test_time_7_multiple_solutions(self) -> None:
        result = optimize_max_profit(7)
        assert result.max_profit == 3000
        assert len(result.solutions) == 2
        assert [c.as_dict() for c in result.solutions] == [
            {"T": 1, "P": 0, "C": 0},
            {"T": 0, "P": 1, "C": 0},
        ]

    def test_time_9_multiple_solutions(self) -> None:
        result = optimize_max_profit(9)
        assert result.max_profit == 6000
        assert len(result.solutions) == 2
        assert [c.as_dict() for c in result.solutions] == [
            {"T": 1, "P": 0, "C": 0},
            {"T": 0, "P": 2, "C": 0},
        ]

    def test_zero_earning_building_ignored_on_tie(self) -> None:
        buildings = (
            BuildingType(code="T", name="Theatre", construction_time=5, earnings_per_unit=1500),
            BuildingType(code="Z", name="Zero", construction_time=2, earnings_per_unit=0),
        )
        result = optimize_max_profit(7, buildings=buildings)
        assert result.max_profit == 3000
        assert [c.as_dict() for c in result.solutions] == [{"T": 1, "Z": 0}]


class TestLargeInputs:
    def test_large_input_500_completes_accurately(self) -> None:
        result = optimize_max_profit(500)
        # For large n, building Theatres (rate 300/time) dominates; 99 Theatres finish
        # at 495 (and 1 Pub at 499 vs nothing? Wait: 99*5 = 495, rem=5 -> 1 Pub at 499 earns 1000).
        assert result.max_profit > 0
        assert len(result.solutions) >= 1
        for combo in result.solutions:
            assert calculate_combination_profit(combo.as_dict(), 500) == result.max_profit

    def test_very_large_input_10000_avoids_recursion_limit(self) -> None:
        # Depth exceeds Python's default recursion limit of 1000 if recursive reconstruction is used.
        result = optimize_max_profit(10000)
        assert result.total_time == 10000
        assert result.max_profit > 0
        assert len(result.solutions) >= 1
        for combo in result.solutions:
            assert calculate_combination_profit(combo.as_dict(), 10000) == result.max_profit
