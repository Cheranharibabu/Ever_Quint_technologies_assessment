"""Unit tests for input validation, model validation, and CLI error handling."""

from __future__ import annotations

import pytest

from algorithm import calculate_combination_profit, optimize_max_profit
from main import main
from models import BuildingType
from validators import ValidationError, validate_buildings, validate_total_time


class TestTotalTimeValidation:
    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [
            (0, 0),
            (7, 7),
            ("0", 0),
            ("13", 13),
            ("  42  ", 42),
        ],
    )
    def test_valid_inputs(self, raw_value: object, expected: int) -> None:
        assert validate_total_time(raw_value) == expected

    @pytest.mark.parametrize("negative_value", [-1, -100, "-1", " -5 "])
    def test_negative_inputs_rejected(self, negative_value: object) -> None:
        with pytest.raises(ValidationError, match="negative"):
            validate_total_time(negative_value)

    @pytest.mark.parametrize(
        "invalid_value",
        [
            "",
            "   ",
            "abc",
            "seven",
            "7.5",
            "7.0",
            "+7",
            "1_000",
            7.5,
            None,
            True,
            False,
            [],
            {},
        ],
    )
    def test_invalid_string_and_type_inputs_rejected(self, invalid_value: object) -> None:
        with pytest.raises(ValidationError):
            validate_total_time(invalid_value)

    def test_optimize_rejects_negative_and_invalid_strings(self) -> None:
        with pytest.raises(ValidationError):
            optimize_max_profit(-5)
        with pytest.raises(ValidationError):
            optimize_max_profit("invalid")


class TestModelAndCatalogValidation:
    def test_empty_buildings_rejected(self) -> None:
        with pytest.raises(ValidationError, match="At least one"):
            validate_buildings([])

    def test_duplicate_building_codes_rejected(self) -> None:
        b1 = BuildingType(code="T", name="Theatre", construction_time=5, earnings_per_unit=1500)
        b2 = BuildingType(code="T", name="Tower", construction_time=3, earnings_per_unit=900)
        with pytest.raises(ValidationError, match="Duplicate"):
            validate_buildings([b1, b2])

    def test_invalid_building_parameters_rejected(self) -> None:
        with pytest.raises(ValueError):
            BuildingType(code="", name="Theatre", construction_time=5, earnings_per_unit=1500)
        with pytest.raises(ValueError):
            BuildingType(code="T", name="Theatre", construction_time=0, earnings_per_unit=1500)
        with pytest.raises(ValueError):
            BuildingType(code="T", name="Theatre", construction_time=5, earnings_per_unit=-100)

    def test_calculate_combination_profit_validation(self) -> None:
        with pytest.raises(ValidationError):
            calculate_combination_profit({"X": 1}, 10)
        with pytest.raises(ValidationError):
            calculate_combination_profit({"T": -1, "P": 0, "C": 0}, 10)
        with pytest.raises(ValidationError):
            calculate_combination_profit({"T": 3, "P": 0, "C": 0}, 10)


class TestCLIValidationAndOutput:
    def test_cli_valid_input_prints_expected_format(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["7"])
        captured = capsys.readouterr()
        assert exit_code == 0
        assert "Maximum Profit: $3000" in captured.out
        assert "1. T: 1 | P: 0 | C: 0" in captured.out
        assert "2. T: 0 | P: 1 | C: 0" in captured.out

    def test_cli_interactive_prompt_valid(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr("builtins.input", lambda _: "8")
        exit_code = main([])
        captured = capsys.readouterr()
        assert exit_code == 0
        assert "Maximum Profit: $4500" in captured.out
        assert "1. T: 1 | P: 0 | C: 0" in captured.out

    def test_cli_invalid_input_returns_error_code(self, capsys: pytest.CaptureFixture[str]) -> None:
        exit_code = main(["abc"])
        captured = capsys.readouterr()
        assert exit_code == 1
        assert "Error:" in captured.err
