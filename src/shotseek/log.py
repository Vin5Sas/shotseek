"""Concise console logging shared by all shotseek modules."""

import logging
import os
import sys

_FORMAT = "[shotseek] %(levelname)s %(message)s"
_configured = False


def setup_logging(verbose: bool = False) -> None:
    """Configure the package logger once. SHOTSEEK_LOG=DEBUG also enables debug."""
    global _configured
    env_level = os.environ.get("SHOTSEEK_LOG", "").upper()
    level = logging.DEBUG if verbose or env_level == "DEBUG" else logging.INFO

    logger = logging.getLogger("shotseek")
    logger.setLevel(level)
    if not _configured:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(handler)
        logger.propagate = False
        _configured = True


def get_logger(name: str) -> logging.Logger:
    """Return a child logger, e.g. get_logger(__name__) -> 'shotseek.ingest'."""
    if not name.startswith("shotseek"):
        name = "shotseek." + name
    return logging.getLogger(name)
