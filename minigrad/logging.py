"""
Centralized logger configuration using Loguru.
"""

import sys
from loguru import logger
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOGS_DIR = PROJECT_ROOT / "temp"


def setup_logging():
    """
    Configure logging for the entire application using Loguru.
    Prevents duplicate handlers from being added.
    """

    LOGS_DIR.mkdir(exist_ok=True)

    # Remove default logger to avoid duplicates
    logger.remove()

    log_level = "INFO"

    # Colorized format for console
    console_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan> | <blue>{function}</blue>:<cyan>{line}</cyan> - "
        "<level>{message}</level>"
    )

    # Console logging (colored)
    logger.add(
        sys.stdout,
        level=log_level,
        format=console_format,
        colorize=True,
        backtrace=False,  # Stops massive tracebacks with multiple lines
        diagnose=False,  # Stops variable value introspection inside the traceback
    )

    # File logging (no colors)
    file_format = "[{time:YYYY-MM-DD HH:mm:ss}] " "[{level}] " "[{name}] - {message}"

    # logger.add(
    #     LOGS_DIR / "app.log",
    #     level=log_level,
    #     format=file_format,
    #     rotation="5 MB",
    #     retention=5,
    #     compression="zip",
    #     backtrace=False,  # Keeps file size small on error events
    #     diagnose=False,  # Keeps sensitive code data out of logs
    # )

    return logger


# Singleton logger instance
logger = setup_logging()
