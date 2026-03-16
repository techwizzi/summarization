"""
logger_setup.py – Redaction-safe structured logging.

IMPORTANT: Raw transcript text must NEVER be passed to the logger.
Only chunk indices, lengths, and status messages are logged.
"""
import logging
import sys
from config import LOG_LEVEL


def get_logger(name: str) -> logging.Logger:
    """Return a named logger with a consistent, redaction-safe format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))
    return logger
