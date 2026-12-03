"""Structured logging service with secret-safe Python logging and JSONL run logs."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.schemas import SolveResponse

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,}|Bearer\s+[0-9A-Za-z\.\-_]+)",
    re.IGNORECASE,
)


class SecretMaskingFilter(logging.Filter):
    """Redact API keys or Bearer tokens from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = _SECRET_PATTERN.sub("[REDACTED]", record.msg)
        if record.args:
            masked_args = []
            for arg in record.args:
                if isinstance(arg, str):
                    masked_args.append(_SECRET_PATTERN.sub("[REDACTED]", arg))
                else:
                    masked_args.append(arg)
            record.args = tuple(masked_args)
        return True


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure application logger with secret-masking filter."""
    logger = logging.getLogger("reasoning_agent")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretMaskingFilter())
        logger.addHandler(handler)
    return logger


class ExecutionLogService:
    """Writes structured JSONL execution records without raw private chain-of-thought or secrets."""

    def __init__(self, log_file: str | Path = "logs/example_runs.jsonl", log_level: str = "INFO") -> None:
        self.log_path = Path(log_file)
        self.logger = configure_logging(log_level)

    def log_run(
        self,
        question: str,
        response: SolveResponse,
        provider: str = "mock",
    ) -> dict[str, Any]:
        """Append a single structured JSONL run record and emit an info log line."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "provider": provider,
            "question": _SECRET_PATTERN.sub("[REDACTED]", question),
            "status": response.status,
            "plan": response.metadata.plan,
            "checks": [check.model_dump() for check in response.metadata.checks],
            "retries": response.metadata.retries,
            "final_response": response.model_dump(),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        self.logger.info(
            "Solved question status=%s retries=%d provider=%s",
            response.status,
            response.metadata.retries,
            provider,
        )
        return record
