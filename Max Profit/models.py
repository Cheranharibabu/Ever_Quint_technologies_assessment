"""Domain models for the Max Profit optimization problem."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class BuildingType:
    """Represents a constructible establishment with configurable parameters."""

    code: str
    name: str
    construction_time: int
    earnings_per_unit: int
    land_width: int = 1
    land_length: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("Building code must be a non-empty string.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Building name must be a non-empty string.")
        if isinstance(self.construction_time, bool) or not isinstance(
            self.construction_time, int
        ):
            raise ValueError("Construction time must be a positive integer.")
        if self.construction_time <= 0:
            raise ValueError("Construction time must be greater than zero.")
        if isinstance(self.earnings_per_unit, bool) or not isinstance(
            self.earnings_per_unit, int
        ):
            raise ValueError("Earnings per unit must be a non-negative integer.")
        if self.earnings_per_unit < 0:
            raise ValueError("Earnings per unit cannot be negative.")
        if isinstance(self.land_width, bool) or not isinstance(self.land_width, int):
            raise ValueError("Land width must be a positive integer.")
        if isinstance(self.land_length, bool) or not isinstance(self.land_length, int):
            raise ValueError("Land length must be a positive integer.")
        if self.land_width <= 0 or self.land_length <= 0:
            raise ValueError("Land dimensions must be greater than zero.")

    @property
    def land_area(self) -> int:
        """Return the total land footprint of this building type."""
        return self.land_width * self.land_length

    @property
    def efficiency_ratio(self) -> float:
        """Return earnings per unit of construction time (used by Smith's rule)."""
        return self.earnings_per_unit / self.construction_time


DEFAULT_BUILDINGS: tuple[BuildingType, ...] = (
    BuildingType(
        code="T",
        name="Theatre",
        construction_time=5,
        earnings_per_unit=1500,
        land_width=2,
        land_length=1,
    ),
    BuildingType(
        code="P",
        name="Pub",
        construction_time=4,
        earnings_per_unit=1000,
        land_width=1,
        land_length=1,
    ),
    BuildingType(
        code="C",
        name="Commercial Park",
        construction_time=10,
        earnings_per_unit=2000,
        land_width=3,
        land_length=1,
    ),
)


@dataclass(frozen=True)
class BuildingCombination:
    """Represents a distinct count combination of constructed buildings."""

    ordered_counts: tuple[tuple[str, int], ...]

    @classmethod
    def from_mapping(cls, counts: Mapping[str, int]) -> BuildingCombination:
        """Create a BuildingCombination preserving the mapping's key order."""
        return cls(tuple((code, int(count)) for code, count in counts.items()))

    def as_dict(self) -> dict[str, int]:
        """Return counts as a standard dictionary keyed by building code."""
        return dict(self.ordered_counts)

    def get(self, code: str, default: int = 0) -> int:
        """Return count for a given building code."""
        for item_code, count in self.ordered_counts:
            if item_code == code:
                return count
        return default

    def format_pipe(self) -> str:
        """Format combination using pipe separators, e.g. 'T: 1 | P: 0 | C: 0'."""
        return " | ".join(f"{code}: {count}" for code, count in self.ordered_counts)

    def format_compact(self) -> str:
        """Format combination using space separators, e.g. 'T: 1 P: 0 C: 0'."""
        return " ".join(f"{code}: {count}" for code, count in self.ordered_counts)

    def __str__(self) -> str:
        return self.format_pipe()


@dataclass(frozen=True)
class OptimizationResult:
    """Contains the optimal profit and all distinct optimal building combinations."""

    total_time: int
    max_profit: int
    solutions: tuple[BuildingCombination, ...]
