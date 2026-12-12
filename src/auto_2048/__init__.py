"""Play 2048 on the Android app through adb and screenshots."""

import argparse
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> None:
    """Run the terminal UI; the solver and the device are picked inside it."""
    parser = argparse.ArgumentParser(description="Play 2048 on the phone, in the terminal.")
    parser.add_argument("--config", help="settings file (default: $XDG_CONFIG_HOME/auto-2048/config.toml)")
    args = parser.parse_args(argv)

    from auto_2048 import log
    from auto_2048.tui import Player

    log.setup()
    Player(args.config).run()


if __name__ == "__main__":
    main(sys.argv[1:])
