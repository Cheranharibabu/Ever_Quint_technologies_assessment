"""Unit tests for CalculationService deterministic arithmetic, time, and constraint checks."""

import pytest

from app.services.calculation_service import CalculationError, CalculationService


def test_basic_arithmetic() -> None:
    assert CalculationService.add(18, 27) == 45
    assert CalculationService.subtract(120, 45) == 75
    assert CalculationService.multiply(8, 12) == 96
    assert CalculationService.divide(144, 12) == 12
    assert CalculationService.add(0.1, 0.2) == 0.3


def test_division_by_zero_and_negative_guard() -> None:
    with pytest.raises(CalculationError, match="Division by zero"):
        CalculationService.divide(10, 0)

    with pytest.raises(CalculationError, match="Negative quantity"):
        CalculationService.subtract(5, 8, allow_negative=False)


def test_percentages() -> None:
    assert CalculationService.percentage(150, 20) == 30
    assert CalculationService.apply_percentage_change(150, 20, increase=False) == 120
    assert CalculationService.apply_percentage_change(80, 15, increase=True) == 92
    assert CalculationService.percent_of(25, 200) == 12.5

    with pytest.raises(CalculationError, match="Division by zero"):
        CalculationService.percent_of(10, 0)


def test_time_parsing_and_boundaries() -> None:
    assert CalculationService.parse_time_to_minutes("14:30") == 870
    assert CalculationService.parse_time_to_minutes("2:30 PM") == 870
    assert CalculationService.parse_time_to_minutes("12:00 AM") == 0
    assert CalculationService.parse_time_to_minutes("12:00 PM") == 720
    assert CalculationService.parse_time_to_minutes("24:00") == 1440

    with pytest.raises(CalculationError):
        CalculationService.parse_time_to_minutes("25:00")
    with pytest.raises(CalculationError):
        CalculationService.parse_time_to_minutes("10:75")


def test_time_difference_and_midnight_crossing() -> None:
    same_day = CalculationService.time_difference("14:30", "18:05")
    assert same_day["minutes"] == 215
    assert same_day["formatted"] == "3 hours 35 minutes"
    assert same_day["crossed_midnight"] is False

    overnight = CalculationService.time_difference("22:45", "06:15", allow_midnight_crossing=True)
    assert overnight["minutes"] == 450
    assert overnight["formatted"] == "7 hours 30 minutes"
    assert overnight["crossed_midnight"] is True

    with pytest.raises(CalculationError):
        CalculationService.time_difference("22:45", "06:15", allow_midnight_crossing=False)


def test_add_duration_and_schedule_availability() -> None:
    added = CalculationService.add_duration("23:30", 45)
    assert added["end_time"] == "00:15"
    assert added["crossed_midnight"] is True

    # Back-to-back boundary: 09:00-10:00 and 10:00-11:30 leave 11:30-12:00 (30 min)
    sched = CalculationService.check_schedule_availability(
        window_start="09:00",
        window_end="12:00",
        busy_intervals=[("09:00", "10:00"), ("10:00", "11:30")],
        required_minutes=30,
    )
    assert sched["available"] is True
    assert sched["matching_slots"] == [
        {"start": "11:30", "end": "12:00", "minutes": 30, "fits_required": True}
    ]

    sched_no = CalculationService.check_schedule_availability(
        window_start="09:00",
        window_end="12:00",
        busy_intervals=[("09:00", "10:00"), ("10:00", "11:30")],
        required_minutes=45,
    )
    assert sched_no["available"] is False


def test_constraints_and_safe_eval() -> None:
    ok = CalculationService.validate_constraints(
        {"red": 3, "green": 6},
        [
            {"type": "non_negative", "target": "red"},
            {"type": "integer", "target": "green"},
            {"type": "sum_lte", "targets": ["red", "green"], "value": 10},
        ],
    )
    assert ok["valid"] is True

    bad = CalculationService.validate_constraints(
        {"x": 5},
        [{"type": "min", "target": "x", "value": 10}, {"type": "max", "target": "x", "value": 4}],
    )
    assert bad["valid"] is False
    assert any("Contradictory bounds" in v for v in bad["violations"])

    assert CalculationService.safe_eval_arithmetic("(a + b) * 2", {"a": 3, "b": 4}) == 14
    with pytest.raises(CalculationError):
        CalculationService.safe_eval_arithmetic("__import__('os').system('echo 1')")
