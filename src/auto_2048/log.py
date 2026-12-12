"""One log for the package: five levels, always in a file.

The TUI owns stdout, so nothing here writes to the terminal: the handler goes to
`AUTO_2048_LOG_FILE`, by default the platform's cache directory
(`~/.cache/auto-2048/auto-2048.log` on Linux), and `AUTO_2048_LOG` picks the level
— `trace`, `debug`, `info`, `warn` or `error`.
"""

import logging
import os
from pathlib import Path

import platformdirs

from auto_2048.config import APP

TRACE = 5
LEVELS: dict[str, int] = {
    "trace": TRACE,
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warn": logging.WARNING,
    "error": logging.ERROR,
}
FORMAT = "%(asctime)s %(levelname)-5s %(name)s: %(message)s"
DEFAULT_PATH = Path(platformdirs.user_cache_dir(APP)) / "auto-2048.log"

logging.addLevelName(TRACE, "TRACE")


def setup(level: str | None = None, path: Path | None = None) -> Path:
    """Point the package's log at a file and a level; safe to call more than once."""
    logger = logging.getLogger("auto_2048")
    name = (level or os.environ.get("AUTO_2048_LOG", "info")).lower()
    logger.setLevel(LEVELS.get(name, logging.INFO))
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    file = path or Path(os.environ.get("AUTO_2048_LOG_FILE") or DEFAULT_PATH)
    file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(file, encoding="utf-8")
    handler.setFormatter(logging.Formatter(FORMAT))
    logger.addHandler(handler)
    logger.propagate = False  # the file is the only destination
    return file


def trace(logger: logging.Logger, message: str, *args: object) -> None:
    """Log at TRACE, one step below DEBUG."""
    logger.log(TRACE, message, *args)
