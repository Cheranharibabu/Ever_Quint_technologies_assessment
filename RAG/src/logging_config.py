"""Structured logging configuration for the RAG system."""

import logging
import sys


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root and application loggers consistently."""
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(level)
    return logging.getLogger("rag")
