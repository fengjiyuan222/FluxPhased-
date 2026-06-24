"""Shared logging configuration for FluxPhased.

Provides `get_logger(name)` for module-level loggers and `configure_logging()`
for one-time root-logger setup (console handler with flush, optional file handler).

Usage in entry points (e.g. train.py):
    from radar_sim.logging_utils import configure_logging, get_logger
    configure_logging(level="INFO", log_file="logs/run.log")
    logger = get_logger(__name__)
    logger.info("Training started")

Usage in library modules:
    from radar_sim.logging_utils import get_logger
    logger = get_logger(__name__)
    logger.debug("...")
"""

import logging
import sys
from typing import Optional

_CONFIGURED = False


class _FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes after every emit, so redirected logs appear
    in real time (replaces the old `functools.partial(print, flush=True)` hack)."""

    def emit(self, record):
        super().emit(record)
        self.flush()


def configure_logging(
    level: str = "INFO",
    log_file: Optional[str] = None,
    fmt: str = "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
) -> None:
    """Configure the root logger once. Safe to call multiple times.

    Args:
        level: logging level name (DEBUG/INFO/WARNING/ERROR).
        log_file: optional path; if given, a FileHandler is attached.
        fmt: log message format string.
    """
    global _CONFIGURED
    if _CONFIGURED:
        # Update level only on re-configuration.
        logging.getLogger().setLevel(getattr(logging, level.upper(), logging.INFO))
        return
    _CONFIGURED = True

    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = logging.Formatter(fmt)

    console = _FlushingStreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # Reduce noise from chatty third-party loggers.
    for noisy in ("PIL", "matplotlib", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger. Call configure_logging() once at startup."""
    return logging.getLogger(name)
