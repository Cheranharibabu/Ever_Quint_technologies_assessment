"""Structured console and file logging utility."""

import logging
import sys
from pathlib import Path
from typing import Optional


def get_logger(name: str = "cifar10", log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a configured logger writing to stdout and optionally a log file.

    Args:
        name: Logger name.
        log_file: Optional path to a log file.
        level: Logging threshold level.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        # Add file handler if a new log_file is requested and not yet attached
        if log_file is not None:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
            existing_files = {
                Path(getattr(h, "baseFilename", ""))
                for h in logger.handlers
                if isinstance(h, logging.FileHandler)
            }
            if log_file.resolve() not in {p.resolve() for p in existing_files if p}:
                file_handler = logging.FileHandler(log_file, encoding="utf-8")
                file_handler.setFormatter(
                    logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
                )
                logger.addHandler(file_handler)
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
