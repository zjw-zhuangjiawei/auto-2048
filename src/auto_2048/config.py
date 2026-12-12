"""The settings that survive a restart, in the platform's config directory.

`--config PATH` wins, then `$AUTO_2048_CONFIG`, then the default.  A file that
does not exist yet is simply the defaults: nothing is written until a setting
actually changes.  Search settings belong to one solver, so swapping solvers
swaps the numbers the search runs with.
"""

import json
import logging
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import platformdirs

logger = logging.getLogger(__name__)

APP = "auto-2048"
DEFAULT_PATH = Path(platformdirs.user_config_dir(APP)) / "config.toml"


@dataclass
class Search:
    """How hard one solver thinks."""

    depth: int = 8
    nodes: int = 2000


@dataclass
class Config:
    """The choices worth keeping: what to drive the game with, and how hard."""

    solver: str = "expectimax"
    swipe_ms: int = 120
    settle_ms: int = 120
    weights_url: str = ""  # empty: the published release
    search: dict[str, Search] = field(default_factory=dict)

    def of(self, solver: str) -> Search:
        """The search settings of one solver, defaulted when never saved."""
        return self.search.get(solver, Search())


def path(argument: str | Path | None = None) -> Path:
    """`--config`, then `$AUTO_2048_CONFIG`, then the XDG default."""
    return Path(argument or os.environ.get("AUTO_2048_CONFIG") or DEFAULT_PATH)


def load(file: Path | None = None) -> Config:
    """The stored settings, or the defaults when the file is missing or broken."""
    file = file or path()
    try:
        with file.open("rb") as stream:
            stored = tomllib.load(stream)
    except FileNotFoundError:
        return Config()
    except tomllib.TOMLDecodeError as exc:
        logger.warning("%s: %s; using the defaults", file, exc)
        return Config()
    search = {
        name: Search(**{key: value for key, value in one.items() if key in Search.__dataclass_fields__})
        for name, one in stored.get("search", {}).items()
    }
    return Config(
        solver=stored.get("solver", Config.solver),
        swipe_ms=stored.get("swipe_ms", Config.swipe_ms),
        settle_ms=stored.get("settle_ms", Config.settle_ms),
        weights_url=stored.get("weights_url", Config.weights_url),
        search=search,
    )


def save(config: Config, file: Path | None = None) -> None:
    """Write the settings; a URL is quoted so it needs no escaping of its own."""
    file = file or path()
    file.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f'solver = "{config.solver}"',
        f"swipe_ms = {config.swipe_ms}",
        f"settle_ms = {config.settle_ms}",
    ]
    if config.weights_url:
        lines.append(f"weights_url = {json.dumps(config.weights_url)}")
    for name, one in config.search.items():
        lines += ["", f"[search.{name}]", f"depth = {one.depth}", f"nodes = {one.nodes}"]
    file.write_text("\n".join(lines) + "\n")
