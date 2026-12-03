"""Interactive Command Line Interface for the Multi-Step Reasoning Agent."""

from __future__ import annotations

import sys

from app.config import get_settings
from app.orchestrator import ReasoningOrchestrator


def run_cli(orchestrator: ReasoningOrchestrator | None = None) -> None:
    """Run an interactive CLI loop accepting multiple reasoning questions."""
    settings = get_settings()
    agent = orchestrator or ReasoningOrchestrator(settings=settings)

    print("=" * 64)
    print("  Multi-Step Reasoning Agent with Self-Checking (CLI)")
    print(f"  Provider: {settings.llm_provider} | Max Retries: {settings.max_retries}")
    print("  Type a question and press Enter. Type 'exit' or 'quit' to stop.")
    print("=" * 64)

    while True:
        try:
            question = input("\nQuestion> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Multi-Step Reasoning Agent. Goodbye!")
            break

        if not question:
            print("Please enter a valid question (or type 'exit' to quit).")
            continue

        if question.lower() in {"exit", "quit", "q"}:
            print("Exiting Multi-Step Reasoning Agent. Goodbye!")
            break

        response = agent.solve(question)
        print(f"\nStatus      : {response.status.upper()}")
        print(f"Answer      : {response.answer}")
        print(f"Explanation : {response.reasoning_visible_to_user}")
        print(f"Retries     : {response.metadata.retries}")
        print("-" * 64)


if __name__ == "__main__":
    run_cli()
    sys.exit(0)
