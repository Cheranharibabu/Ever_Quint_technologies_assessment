"""Unit tests for Pydantic schemas and configuration validation."""

import pytest
from pydantic import ValidationError

from app.config import ConfigurationError, Settings
from app.schemas import ResponseMetadata, SolveRequest, SolveResponse, VerificationCheck


def test_solve_request_validation() -> None:
    req = SolveRequest(question="  What is 2 + 2?  ")
    assert req.question == "What is 2 + 2?"

    with pytest.raises(ValidationError):
        SolveRequest(question="   ")


def test_solve_response_schema() -> None:
    resp = SolveResponse(
        answer="9 apples",
        status="success",
        reasoning_visible_to_user="Alice has 3 red apples and 6 green apples, giving a total of 9 apples.",
        metadata=ResponseMetadata(
            plan="Identify quantities, calculate green apples, and calculate the total.",
            checks=[
                VerificationCheck(
                    check_name="Total calculation",
                    passed=True,
                    details="3 + 6 = 9.",
                )
            ],
            retries=0,
        ),
    )
    dumped = resp.model_dump()
    assert dumped["status"] == "success"
    assert dumped["metadata"]["retries"] == 0


def test_missing_api_keys_raise_configuration_error() -> None:
    gemini_cfg = Settings(llm_provider="gemini", gemini_api_key="")
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        gemini_cfg.validate_active_provider()

    openai_cfg = Settings(llm_provider="openai", openai_api_key="")
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY"):
        openai_cfg.validate_active_provider()


def test_masked_summary_never_exposes_secrets() -> None:
    cfg = Settings(llm_provider="gemini", gemini_api_key="AIzaSySuperSecretKey1234567890")
    summary = str(cfg.masked_summary())
    assert "AIzaSySuperSecretKey" not in summary
    assert cfg.masked_summary()["gemini_api_key_configured"] is True
