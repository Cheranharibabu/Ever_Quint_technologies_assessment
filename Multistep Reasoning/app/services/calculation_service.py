"""Deterministic calculation service for arithmetic, percentages, time, and constraints."""

from __future__ import annotations

import ast
import operator
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any


class CalculationError(ValueError):
    """Raised when a mathematical, time, or constraint calculation fails validation."""


_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_TIME_24H_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")
_TIME_12H_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(AM|PM|am|pm)\s*$")


def _to_decimal(value: Any, name: str = "value") -> Decimal:
    """Convert numeric input to Decimal safely."""
    if isinstance(value, bool):
        raise CalculationError(f"Invalid numeric {name}: boolean is not a number.")
    if isinstance(value, Decimal):
        return value
    try:
        dec = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise CalculationError(f"Invalid numeric {name}: {value!r}") from exc
    if not dec.is_finite():
        raise CalculationError(f"Non-finite numeric {name}: {value!r}")
    return dec


def _normalize_number(dec: Decimal) -> int | float:
    """Convert Decimal to int when exact, else float rounded cleanly."""
    quantized = dec.quantize(Decimal("1e-10"), rounding=ROUND_HALF_UP) if dec != dec.to_integral_value() else dec
    normalized = quantized.normalize()
    if normalized == normalized.to_integral_value():
        return int(normalized)
    return float(normalized)


class CalculationService:
    """Deterministic Python math, percentage, time, schedule, and constraint operations."""

    @staticmethod
    def add(a: float | int | str, b: float | int | str) -> int | float:
        """Add two numbers accurately."""
        res = _to_decimal(a, "a") + _to_decimal(b, "b")
        return _normalize_number(res)

    @staticmethod
    def subtract(
        a: float | int | str,
        b: float | int | str,
        allow_negative: bool = True,
    ) -> int | float:
        """Subtract b from a, optionally enforcing non-negative output."""
        res = _to_decimal(a, "a") - _to_decimal(b, "b")
        if not allow_negative and res < 0:
            raise CalculationError(
                f"Negative quantity not allowed: {a} - {b} = {_normalize_number(res)}."
            )
        return _normalize_number(res)

    @staticmethod
    def multiply(a: float | int | str, b: float | int | str) -> int | float:
        """Multiply two numbers accurately."""
        res = _to_decimal(a, "a") * _to_decimal(b, "b")
        return _normalize_number(res)

    @staticmethod
    def divide(a: float | int | str, b: float | int | str) -> int | float:
        """Divide a by b with explicit division-by-zero protection."""
        num = _to_decimal(a, "numerator")
        den = _to_decimal(b, "denominator")
        if den == 0:
            raise CalculationError("Division by zero is not allowed.")
        res = num / den
        return _normalize_number(res)

    @staticmethod
    def sum_values(values: list[float | int | str]) -> int | float:
        """Sum a list of numeric values."""
        if not values:
            raise CalculationError("Cannot sum an empty list of values.")
        total = Decimal("0")
        for idx, item in enumerate(values):
            total += _to_decimal(item, f"values[{idx}]")
        return _normalize_number(total)

    @staticmethod
    def percentage(value: float | int | str, percent: float | int | str) -> int | float:
        """Calculate `percent`% of `value`."""
        base = _to_decimal(value, "value")
        pct = _to_decimal(percent, "percent")
        res = (base * pct) / Decimal("100")
        return _normalize_number(res)

    @staticmethod
    def apply_percentage_change(
        value: float | int | str,
        percent: float | int | str,
        increase: bool = True,
    ) -> int | float:
        """Increase or decrease a value by a percentage."""
        base = _to_decimal(value, "value")
        pct = _to_decimal(percent, "percent")
        delta = (base * pct) / Decimal("100")
        res = base + delta if increase else base - delta
        return _normalize_number(res)

    @staticmethod
    def percent_of(part: float | int | str, whole: float | int | str) -> int | float:
        """Calculate what percentage `part` is of `whole`."""
        p = _to_decimal(part, "part")
        w = _to_decimal(whole, "whole")
        if w == 0:
            raise CalculationError("Division by zero: whole cannot be 0 when computing percentage.")
        res = (p / w) * Decimal("100")
        return _normalize_number(res)

    @staticmethod
    def parse_time_to_minutes(time_str: str) -> int:
        """Parse 24-hour (HH:MM) or 12-hour (H:MM AM/PM) time string into minutes since midnight."""
        if not isinstance(time_str, str) or not time_str.strip():
            raise CalculationError(f"Invalid time string: {time_str!r}")

        cleaned = time_str.strip()
        match_12 = _TIME_12H_RE.match(cleaned)
        if match_12:
            hour = int(match_12.group(1))
            minute = int(match_12.group(2) or 0)
            meridiem = match_12.group(3).upper()
            if hour < 1 or hour > 12 or minute < 0 or minute > 59:
                raise CalculationError(f"Time out of valid 12-hour bounds: {time_str!r}")
            if meridiem == "AM":
                hour = 0 if hour == 12 else hour
            else:
                hour = 12 if hour == 12 else hour + 12
            return hour * 60 + minute

        match_24 = _TIME_24H_RE.match(cleaned)
        if match_24:
            hour = int(match_24.group(1))
            minute = int(match_24.group(2))
            if hour == 24 and minute == 0:
                return 1440
            if hour < 0 or hour > 23 or minute < 0 or minute > 59:
                raise CalculationError(f"Time out of valid 24-hour bounds: {time_str!r}")
            return hour * 60 + minute

        raise CalculationError(f"Unrecognized time format: {time_str!r}")

    @staticmethod
    def format_minutes_as_clock(total_minutes: int) -> str:
        """Format minutes since midnight into 24-hour HH:MM string."""
        if total_minutes < 0:
            raise CalculationError(f"Clock minutes cannot be negative: {total_minutes}")
        minutes_in_day = total_minutes % 1440
        hours, mins = divmod(minutes_in_day, 60)
        return f"{hours:02d}:{mins:02d}"

    @staticmethod
    def format_duration(total_minutes: int | float) -> str:
        """Format a duration in minutes into a human-readable hours and minutes string."""
        if total_minutes < 0:
            raise CalculationError(f"Duration cannot be negative: {total_minutes}")
        rounded = int(round(total_minutes))
        hours, minutes = divmod(rounded, 60)
        parts: list[str] = []
        if hours > 0:
            parts.append(f"{hours} {'hour' if hours == 1 else 'hours'}")
        if minutes > 0 or not parts:
            parts.append(f"{minutes} {'minute' if minutes == 1 else 'minutes'}")
        return " ".join(parts)

    @classmethod
    def time_difference(
        cls,
        start_time: str,
        end_time: str,
        allow_midnight_crossing: bool = True,
    ) -> dict[str, Any]:
        """Compute duration between start_time and end_time, supporting midnight crossing."""
        start_min = cls.parse_time_to_minutes(start_time)
        end_min = cls.parse_time_to_minutes(end_time)

        crossed_midnight = False
        if end_min < start_min:
            if not allow_midnight_crossing:
                raise CalculationError(
                    f"End time {end_time} is earlier than start time {start_time}."
                )
            diff = (1440 - start_min) + end_min
            crossed_midnight = True
        else:
            diff = end_min - start_min

        hours, remaining = divmod(diff, 60)
        return {
            "start_minutes": start_min,
            "end_minutes": end_min,
            "minutes": diff,
            "hours": hours,
            "remaining_minutes": remaining,
            "crossed_midnight": crossed_midnight,
            "formatted": cls.format_duration(diff),
        }

    @classmethod
    def add_duration(cls, start_time: str, duration_minutes: int | float) -> dict[str, Any]:
        """Add duration_minutes to start_time and report day rollover."""
        dur = _to_decimal(duration_minutes, "duration_minutes")
        if dur < 0:
            raise CalculationError(f"Duration cannot be negative: {duration_minutes}")
        start_min = cls.parse_time_to_minutes(start_time)
        total = start_min + int(dur)
        day_offset, minute_of_day = divmod(total, 1440)
        return {
            "start_time": cls.format_minutes_as_clock(start_min),
            "end_time": cls.format_minutes_as_clock(minute_of_day),
            "duration_minutes": int(dur),
            "day_offset": day_offset,
            "crossed_midnight": day_offset > 0,
        }

    @classmethod
    def duration_total(cls, durations_minutes: list[int | float]) -> dict[str, Any]:
        """Sum multiple non-negative durations in minutes."""
        if not durations_minutes:
            raise CalculationError("No durations provided.")
        total = 0
        for idx, dur in enumerate(durations_minutes):
            val = _to_decimal(dur, f"durations[{idx}]")
            if val < 0:
                raise CalculationError(f"Duration cannot be negative: {dur}")
            total += int(round(float(val)))
        return {
            "minutes": total,
            "hours": total // 60,
            "remaining_minutes": total % 60,
            "formatted": cls.format_duration(total),
        }

    @classmethod
    def check_schedule_availability(
        cls,
        window_start: str,
        window_end: str,
        busy_intervals: list[tuple[str, str]],
        required_minutes: int,
    ) -> dict[str, Any]:
        """Check available gaps inside [window_start, window_end] given busy intervals.

        Boundary rule: back-to-back meetings (e.g. 10:00-11:00 and 11:00-12:00) do not overlap.
        """
        if required_minutes <= 0:
            raise CalculationError("Required meeting duration must be positive.")

        win_start = cls.parse_time_to_minutes(window_start)
        win_end = cls.parse_time_to_minutes(window_end)
        if win_end <= win_start:
            raise CalculationError("Schedule window_end must be after window_start.")

        parsed_busy: list[tuple[int, int]] = []
        for s_str, e_str in busy_intervals:
            s_min = cls.parse_time_to_minutes(s_str)
            e_min = cls.parse_time_to_minutes(e_str)
            if e_min <= s_min:
                raise CalculationError(f"Invalid busy interval {s_str} - {e_str}: end <= start.")
            clamped_s = max(s_min, win_start)
            clamped_e = min(e_min, win_end)
            if clamped_s < clamped_e:
                parsed_busy.append((clamped_s, clamped_e))

        parsed_busy.sort(key=lambda item: item[0])
        merged: list[tuple[int, int]] = []
        for s_min, e_min in parsed_busy:
            if not merged or s_min > merged[-1][1]:
                merged.append((s_min, e_min))
            else:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e_min))

        free_slots: list[dict[str, Any]] = []
        cursor = win_start
        for s_min, e_min in merged:
            if s_min > cursor:
                gap = s_min - cursor
                free_slots.append(
                    {
                        "start": cls.format_minutes_as_clock(cursor),
                        "end": cls.format_minutes_as_clock(s_min),
                        "minutes": gap,
                        "fits_required": gap >= required_minutes,
                    }
                )
            cursor = max(cursor, e_min)

        if cursor < win_end:
            gap = win_end - cursor
            free_slots.append(
                {
                    "start": cls.format_minutes_as_clock(cursor),
                    "end": cls.format_minutes_as_clock(win_end),
                    "minutes": gap,
                    "fits_required": gap >= required_minutes,
                }
            )

        matching = [slot for slot in free_slots if slot["fits_required"]]
        return {
            "available": len(matching) > 0,
            "matching_slots": matching,
            "all_free_slots": free_slots,
            "required_minutes": required_minutes,
        }

    @staticmethod
    def validate_constraints(
        values: dict[str, int | float | str],
        constraints: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Validate numeric constraints and detect violations or contradictions.

        Supported constraint types:
        - {"type": "non_negative", "target": "x"}
        - {"type": "positive", "target": "x"}
        - {"type": "integer", "target": "x"}
        - {"type": "min", "target": "x", "value": 5}
        - {"type": "max", "target": "x", "value": 10}
        - {"type": "equals", "target": "x", "value": 10}
        - {"type": "sum_lte", "targets": ["x", "y"], "value": 100}
        - {"type": "sum_equals", "targets": ["x", "y"], "value": 100}
        """
        violations: list[str] = []
        parsed: dict[str, Decimal] = {}
        for k, v in values.items():
            parsed[k] = _to_decimal(v, k)

        # Detect impossible min/max bounds on the same variable
        min_bounds: dict[str, Decimal] = {}
        max_bounds: dict[str, Decimal] = {}

        for rule in constraints:
            rtype = str(rule.get("type", "")).lower()
            target = rule.get("target")

            if rtype in {"non_negative", "positive", "integer", "min", "max", "equals"}:
                if target not in parsed:
                    violations.append(f"Missing variable {target!r} for {rtype} constraint.")
                    continue
                val = parsed[target]

                if rtype == "non_negative" and val < 0:
                    violations.append(f"{target} ({_normalize_number(val)}) must be non-negative.")
                elif rtype == "positive" and val <= 0:
                    violations.append(f"{target} ({_normalize_number(val)}) must be positive.")
                elif rtype == "integer" and val != val.to_integral_value():
                    violations.append(f"{target} ({_normalize_number(val)}) must be an integer.")
                elif rtype == "min":
                    bound = _to_decimal(rule["value"], "min bound")
                    min_bounds[target] = max(min_bounds.get(target, bound), bound)
                    if val < bound:
                        violations.append(f"{target} ({_normalize_number(val)}) is below minimum {_normalize_number(bound)}.")
                elif rtype == "max":
                    bound = _to_decimal(rule["value"], "max bound")
                    max_bounds[target] = min(max_bounds.get(target, bound), bound)
                    if val > bound:
                        violations.append(f"{target} ({_normalize_number(val)}) exceeds maximum {_normalize_number(bound)}.")
                elif rtype == "equals":
                    bound = _to_decimal(rule["value"], "equals bound")
                    if val != bound:
                        violations.append(f"{target} ({_normalize_number(val)}) does not equal {_normalize_number(bound)}.")

            elif rtype in {"sum_lte", "sum_gte", "sum_equals"}:
                targets = rule.get("targets", [])
                missing = [t for t in targets if t not in parsed]
                if missing:
                    violations.append(f"Missing variables {missing} for {rtype} constraint.")
                    continue
                total = sum((parsed[t] for t in targets), Decimal("0"))
                bound = _to_decimal(rule["value"], "sum bound")
                if rtype == "sum_lte" and total > bound:
                    violations.append(f"Sum of {targets} ({_normalize_number(total)}) exceeds {_normalize_number(bound)}.")
                elif rtype == "sum_gte" and total < bound:
                    violations.append(f"Sum of {targets} ({_normalize_number(total)}) is below {_normalize_number(bound)}.")
                elif rtype == "sum_equals" and total != bound:
                    violations.append(f"Sum of {targets} ({_normalize_number(total)}) does not equal {_normalize_number(bound)}.")
            else:
                violations.append(f"Unsupported constraint type: {rtype!r}")

        for var_name, min_val in min_bounds.items():
            if var_name in max_bounds and min_val > max_bounds[var_name]:
                violations.append(
                    f"Contradictory bounds on {var_name}: min {_normalize_number(min_val)} > max {_normalize_number(max_bounds[var_name])}."
                )

        return {"valid": len(violations) == 0, "violations": violations}

    @classmethod
    def safe_eval_arithmetic(
        cls,
        expression: str,
        variables: dict[str, int | float | str] | None = None,
    ) -> int | float:
        """Safely evaluate an arithmetic expression via Python AST without eval()."""
        if not isinstance(expression, str) or not expression.strip():
            raise CalculationError("Arithmetic expression must be a non-empty string.")
        env: dict[str, Decimal] = {}
        if variables:
            for k, v in variables.items():
                env[k] = _to_decimal(v, k)

        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except SyntaxError as exc:
            raise CalculationError(f"Invalid arithmetic expression: {expression!r}") from exc

        def _eval_node(node: ast.AST) -> Decimal:
            if isinstance(node, ast.Expression):
                return _eval_node(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return _to_decimal(node.value, "literal")
            if isinstance(node, ast.Name):
                if node.id not in env:
                    raise CalculationError(f"Unknown variable in expression: {node.id!r}")
                return env[node.id]
            if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
                return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
            if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
                left = _eval_node(node.left)
                right = _eval_node(node.right)
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                    raise CalculationError("Division by zero is not allowed.")
                if isinstance(node.op, ast.Pow) and abs(right) > Decimal("100"):
                    raise CalculationError("Exponent magnitude exceeds safe limit (100).")
                return _to_decimal(_BIN_OPS[type(node.op)](left, right), "operation result")
            raise CalculationError(f"Disallowed syntax in expression: {ast.dump(node)}")

        result = _eval_node(tree)
        return _normalize_number(result)

    @classmethod
    def execute_operation(
        cls,
        operation: str,
        args: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> Any:
        """Execute a named calculation operation, resolving $var references from context."""
        ctx = context or {}
        resolved: dict[str, Any] = {}
        for key, val in args.items():
            if isinstance(val, str) and val.startswith("$"):
                ref_name = val[1:]
                if ref_name not in ctx:
                    raise CalculationError(f"Unresolved variable reference: {val}")
                resolved[key] = ctx[ref_name]
            elif isinstance(val, list):
                resolved[key] = [
                    ctx[item[1:]] if isinstance(item, str) and item.startswith("$") and item[1:] in ctx else item
                    for item in val
                ]
            else:
                resolved[key] = val

        op = operation.strip().lower()
        if op == "add":
            return cls.add(resolved["a"], resolved["b"])
        if op == "subtract":
            return cls.subtract(resolved["a"], resolved["b"], allow_negative=resolved.get("allow_negative", True))
        if op == "multiply":
            return cls.multiply(resolved["a"], resolved["b"])
        if op == "divide":
            return cls.divide(resolved["a"], resolved["b"])
        if op == "sum_values":
            return cls.sum_values(resolved["values"])
        if op == "percentage":
            return cls.percentage(resolved["value"], resolved["percent"])
        if op == "apply_percentage_change":
            return cls.apply_percentage_change(resolved["value"], resolved["percent"], increase=resolved.get("increase", True))
        if op == "percent_of":
            return cls.percent_of(resolved["part"], resolved["whole"])
        if op == "time_difference":
            return cls.time_difference(
                resolved["start_time"],
                resolved["end_time"],
                allow_midnight_crossing=resolved.get("allow_midnight_crossing", True),
            )
        if op == "add_duration":
            return cls.add_duration(resolved["start_time"], resolved["duration_minutes"])
        if op == "duration_total":
            return cls.duration_total(resolved["durations_minutes"])
        if op == "check_schedule_availability":
            return cls.check_schedule_availability(
                resolved["window_start"],
                resolved["window_end"],
                [tuple(pair) for pair in resolved["busy_intervals"]],
                int(resolved["required_minutes"]),
            )
        if op == "validate_constraints":
            return cls.validate_constraints(resolved["values"], resolved["constraints"])
        if op == "safe_eval_arithmetic":
            return cls.safe_eval_arithmetic(resolved["expression"], variables=resolved.get("variables") or ctx)

        raise CalculationError(f"Unsupported calculation operation: {operation!r}")
