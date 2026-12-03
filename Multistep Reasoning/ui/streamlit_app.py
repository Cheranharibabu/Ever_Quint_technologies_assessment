"""Optional Streamlit demonstration UI for the Multi-Step Reasoning Agent."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when running `streamlit run ui/streamlit_app.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from app.config import get_settings  # noqa: E402
from app.orchestrator import ReasoningOrchestrator  # noqa: E402

EXAMPLE_QUESTIONS = [
    "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?",
    "Alice has 3 red apples and twice as many green apples as red. How many apples does she have?",
    "A store offers a 20% discount on a $150 jacket. What is the final price?",
    "A night train departs at 22:45 and arrives the next morning at 06:15. How long is the trip?",
    "A shirt costs $40 after an unspecified discount, plus tax. What was the original price?",
    "A box holds at most 10 items, and it currently contains 12 red balls and 3 blue balls. How many more balls can fit?",
]


def main() -> None:
    """Render the Streamlit interface."""
    st.set_page_config(
        page_title="Multi-Step Reasoning Agent",
        page_icon="🧠",
        layout="centered",
    )

    settings = get_settings()
    st.title("Multi-Step Reasoning Agent with Self-Checking")
    st.caption(
        f"Three-stage architecture: Planner → Executor → Independent Verifier | "
        f"Provider: `{settings.llm_provider}` (`{settings.active_model_name()}`)"
    )

    with st.sidebar:
        st.header("Example Questions")
        selected_example = st.selectbox(
            "Choose a sample problem",
            options=["-- Custom Question --"] + EXAMPLE_QUESTIONS,
        )
        st.divider()
        st.markdown(
            f"**Max Retries:** `{settings.max_retries}`\n\n"
            f"**Temperature:** `{settings.temperature}`"
        )

    default_text = "" if selected_example == "-- Custom Question --" else selected_example
    question = st.text_area(
        "Enter your reasoning or word problem:",
        value=default_text,
        height=120,
        placeholder="e.g., Alice has 3 red apples and twice as many green apples as red. How many apples does she have?",
    )

    if st.button("Solve", type="primary", use_container_width=True):
        if not question.strip():
            st.warning("Please enter a question before clicking Solve.")
            return

        orchestrator = ReasoningOrchestrator(settings=settings)
        with st.spinner("Running Planner -> Executor -> Verifier..."):
            result = orchestrator.solve(question)

        col1, col2 = st.columns([3, 1])
        with col1:
            if result.status == "success":
                st.success(f"Status: {result.status.upper()}")
            else:
                st.error(f"Status: {result.status.upper()}")
        with col2:
            st.metric("Retries", result.metadata.retries)

        st.subheader("Final Answer")
        st.info(result.answer)

        st.subheader("Explanation")
        st.write(result.reasoning_visible_to_user)

        with st.expander("Verification Summary & Execution Plan"):
            st.markdown(f"**Concise Plan:** {result.metadata.plan}")
            st.markdown("**Verification Checks:**")
            for check in result.metadata.checks:
                icon = "✅" if check.passed else "❌"
                st.markdown(f"- {icon} **{check.check_name}**: {check.details}")


if __name__ == "__main__":
    main()
