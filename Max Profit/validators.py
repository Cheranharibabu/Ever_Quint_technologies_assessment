"""Input validation utilities for the Max Profit optimizer."""

from __future__ import annotations

import re
from typing import Sequence

from models import BuildingType

_NON_NEGATIVE_INT_RE = re.compile(r"^\d+$")
_NEGATIVE_INT_RE = re.compile(r"^-\d+$")


class ValidationError(ValueError):
    """Raised when user input or problem configuration fails validation."""


def validate_total_time(raw_value: object) -> int:
    """Validate and convert total available construction time to a non-negative int.

    Accepts integers and digit-only strings (with optional surrounding whitespace).
    Rejects booleans, floats, negative numbers, empty strings, and non-numeric values.
    """
    if isinstance(raw_value, bool):
        raise ValidationError("Total available time must be a non-negative integer, not a boolean.")

    if isinstance(raw_value, int):
        if raw_value < 0:
            raise ValidationError("Total available time cannot be negative.")
        return raw_value

    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if not cleaned:
            raise ValidationError("Total available time cannot be empty.")
        if _NEGATIVE_INT_RE.fullmatch(cleaned):
            raise ValidationError("Total available time cannot be negative.")
        if _NON_NEGATIVE_INT_RE.fullmatch(cleaned):
            return int(cleaned)
        raise ValidationError(
            f"Invalid total available time '{raw_value}'. Please enter a non-negative integer."
        )

    raise ValidationError(
        f"Invalid total available time of type {type(raw_value).__name__}. "
        "Please enter a non-negative integer."
    )


def validate_buildings(buildings: Sequence[BuildingType]) -> tuple[BuildingType, ...]:
    """Validate that the building catalog is non-empty and has unique codes."""
    if not buildings:
        raise ValidationError("At least one building type must be provided.")

    seen_codes: set[str] = set()
    validated: list[BuildingType] = []
    for building in buildings:
        if not isinstance(building, BuildingType):
            raise ValidationError("All entries in buildings must be BuildingType instances.")
        if building.code in seen_codes:
            raise ValidationError(f"Duplicate building code detected: '{building.code}'.")
        seen_codes.add(building.code)
        validated.append(building)

    return tuple(validated)
