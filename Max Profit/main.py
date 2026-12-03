"""Command-line interface for the Max Profit Optimization application."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from algorithm import optimize_max_profit
from models import OptimizationResult
from validators import ValidationError


def format_result(result: OptimizationResult) -> str:
    """Format optimization results in the required human-readable CLI layout."""
    lines: list[str] = [
        "",
        "========== MAX PROFIT RESULT ==========",
        "",
        f"Maximum Profit: ${result.max_profit}",
        "",
        "Optimal Solutions:",
        "",
    ]

    for index, combination in enumerate(result.solutions, start=1):
        lines.append(f"{index}. {combination.format_pipe()}")

    lines.extend(["", "======================================="])
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find optimal building combinations to maximize profit over available time."
    )
    parser.add_argument(
        "time",
        nargs="?",
        help="Total available construction time (non-negative integer). Prompts if omitted.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the Max Profit CLI and return an exit status code."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    raw_time: object
    if args.time is not None:
        raw_time = args.time
    else:
        try:
            raw_time = input("Enter total available time: ")
        except (EOFError, KeyboardInterrupt):
            print("\nInput cancelled.", file=sys.stderr)
            return 1

    try:
        result = optimize_max_profit(raw_time)
    except ValidationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
