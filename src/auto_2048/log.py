"""One log for the package: five levels, always in a file.

The TUI owns stdout, so nothing here writes to the terminal unless a run asks for
it (`stream=True`, for a training run); the handler goes to
`AUTO_2048_LOG_FILE`, by default the platform's cache directory
(`~/.cache/auto-2048/auto-2048.log` on Linux), and `AUTO_2048_LOG` picks the level
— `trace`, `debug`, `info`, `warn` or `error`.  The app and a training run write
different files (`auto-2048.log`, `learn.log`), so they can run at the same time.
"""

import logging
import os
import sys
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


def default_path(name: str = "auto-2048") -> Path:
    """Where a log lands when no path is given: one file per `name`."""
    return DEFAULT_PATH.with_name(f"{name}.log")


def setup(level: str | None = None, path: Path | None = None, name: str = "auto-2048", stream: bool = False) -> Path:
    """Point the package's log at a file and a level; safe to call more than once.

    `stream` puts the same lines on stdout as well, for a run whose output is the
    point — a training run — rather than one that owns the terminal.
    """
    logger = logging.getLogger("auto_2048")
    chosen = (level or os.environ.get("AUTO_2048_LOG", "info")).lower()
    logger.setLevel(LEVELS.get(chosen, logging.INFO))
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    file = path or Path(os.environ.get("AUTO_2048_LOG_FILE") or default_path(name))
    file.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(file, encoding="utf-8")
    handler.setFormatter(logging.Formatter(FORMAT))
    logger.addHandler(handler)
    if stream:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console)
    logger.propagate = False  # the handlers are the only destination
    return file


def trace(logger: logging.Logger, message: str, *args: object) -> None:
    """Log at TRACE, one step below DEBUG."""
    logger.log(TRACE, message, *args)
