"""A terminal UI: the board, the score, and the keys that steer the loop.

The move loop runs in a worker thread because every step blocks on adb, and
Textual's app stays responsive in the main thread with it.
"""

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Footer,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    RichLog,
    Static,
)
from textual.worker import Worker

from auto_2048 import adb, learn, play
from auto_2048 import config as settings
from auto_2048.board import SIZE, Board
from auto_2048.play import Game
from auto_2048.solver import SOLVERS, register

logger = logging.getLogger(__name__)

# A ramp through the terminal's own sixteen colours, by log2 of the tile's value.
# Only `ansi_*` names reach those colours: a bare "cyan" is RGB on Textual's side,
# and `bright_cyan` does not parse at all.  The bold steps are a weight, not a
# brightness, because a scheme may map bright and normal to the same colour.
TILE_STYLES = {
    1: "ansi_bright_black",  # 2
    2: "ansi_cyan",  # 4
    3: "ansi_green",  # 8
    4: "ansi_yellow",  # 16
    5: "ansi_red",  # 32
    6: "ansi_magenta",  # 64
    7: "bold ansi_cyan",  # 128
    8: "bold ansi_green",  # 256
    9: "bold ansi_yellow",  # 512
    10: "bold ansi_red",  # 1024
    11: "bold underline ansi_magenta",  # 2048
}
TOP_TILE = "bold underline reverse"  # past 2048: no colour is safe on every background
# Every colour comes from the terminal's own sixteen; nothing is painted over the
# background you chose, so this is right on a light terminal too.
THEME = "ansi-dark"


CELL = 6  # the inside width of one tile
BAR = "[ansi_bright_black]"
ARROWS = {"left": "←", "right": "→", "up": "↑", "down": "↓"}


def _rule(left: str, joint: str, right: str) -> str:
    return f"{BAR}{left}{joint.join('─' * CELL for _ in range(SIZE))}{right}[/]"


def board_text(board: Board) -> str:
    """The board as Rich markup: a drawn grid, one tile style per value."""
    lines = [_rule("┌", "┬", "┐")]
    for index, row in enumerate(board.rows):
        cells = []
        for value in row:
            if not value:
                cells.append(f"{BAR}{'·':^{CELL}}[/]")
            else:
                style = TILE_STYLES.get(value.bit_length() - 1, TOP_TILE)
                cells.append(f"[{style}]{value:>{CELL}}[/]")
        lines.append(f"{BAR}│[/]" + f"{BAR}│[/]".join(cells) + f"{BAR}│[/]")
        last = index == SIZE - 1
        lines.append(_rule("└", "┴", "┘") if last else _rule("├", "┼", "┤"))
    return "\n".join(lines)


def stats_text(game: Game, started: float, screen_score: int | None = None) -> str:
    """The right-hand block: one aligned label per line."""

    def row(label: str, value: str) -> str:
        return f"{BAR}{label:<8}[/]{value}"

    minutes = max((time.monotonic() - started) / 60, 1 / 60)
    lines = [
        row("SCORE", f"[bold]{game.score:,}[/]"),
        row("MOVES", f"{game.moves:,}   max {game.best}"),
        row("SPAWN", f"2s {game.spawns[2]}   4s {game.spawns[4]}"),
        row("RATE", f"{game.moves / minutes:.0f} moves/min"),
    ]
    if screen_score is not None:
        lines.append(row("SCREEN", f"{screen_score:,}"))
    return "\n".join(lines)


class DeviceScreen(ModalScreen[str | None]):
    """Pick the device to drive, or connect a new one."""

    BINDINGS = [
        Binding("escape", "cancel", "cancel"),
        Binding("r", "refresh", "refresh"),
        Binding("c", "address", "connect"),
    ]
    CSS = """
    DeviceScreen { align: center middle; }
    Vertical { width: 60; height: auto; padding: 1 2; background: $surface; border: round $accent; }
    ListView { height: auto; max-height: 10; }
    #address { margin-top: 1; }
    Button { width: 100%; }
    """

    def __init__(self) -> None:
        super().__init__()
        self.found: list[adb.Device] = []

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(
                "enter picks one · c connects a new one · r refreshes · esc cancels",
                id="hint",
            )
            yield ListView(id="devices")
            yield Input(placeholder="host:port, or host:port code to pair first", id="address")
            yield Button("connect", id="connect", variant="primary")

    def on_mount(self) -> None:
        self.action_refresh()
        last = self._last_address()
        if last:
            self.query_one("#address", Input).value = last

    def _last_address(self) -> str:
        """The device we drove last, when it was a network one."""
        serial = adb.current.serial if adb.current is not None else ""
        return serial if ":" in serial else ""

    def action_address(self) -> None:
        self.query_one("#address", Input).focus()

    def action_refresh(self) -> None:
        self.found = adb.devices()
        view = self.query_one("#devices", ListView)
        view.clear()
        for device in self.found:
            chosen = adb.current is not None and adb.current.serial == device.serial
            view.append(ListItem(Label(f"{'●' if chosen else '○'} {device}")))
        if self.found:
            view.focus()
            view.index = next((i for i, d in enumerate(self.found) if d.online), 0)
        else:
            self.query_one("#address", Input).focus()

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        if 0 <= (event.index or 0) < len(self.found):
            self.dismiss(self.found[event.index].serial)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.action_connect()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.action_connect()

    def action_connect(self) -> None:
        """`host:port` connects; `host:port code` pairs first."""
        tokens = self.query_one("#address", Input).value.split()
        if not tokens:
            self.action_address()
            return
        try:
            if len(tokens) > 1:
                adb.pair(tokens[0], tokens[1])
                self.notify(f"paired {tokens[0]} — now enter its debug host:port")
            else:
                self.dismiss(adb.connect(tokens[0]).serial)
        except RuntimeError as exc:
            self.notify(str(exc), severity="error")


class SettingsScreen(ModalScreen[dict[str, int] | None]):
    """The numbers that decide how the phone is driven, and how hard it thinks."""

    # id, label, hint, low, high — the range is what the phone can plausibly take.
    FIELDS = (
        ("swipe", "swipe ms", "the drag the game has to see", 20, 1000),
        ("settle", "settle ms", "wait for the slide before reading the board", 40, 500),
        ("depth", "search depth", "plies this solver searches", 1, 12),
        ("nodes", "search nodes", "node budget per move", 200, 20000),
    )
    BINDINGS = [Binding("escape", "cancel", "cancel")]
    CSS = """
    SettingsScreen { align: center middle; }
    Vertical { width: 56; height: auto; padding: 1 2; background: $surface; border: round $accent; }
    Input { margin: 0 0 1 0; }
    """

    def __init__(self, current: dict[str, int]) -> None:
        super().__init__()
        self.current = current

    def compose(self) -> ComposeResult:
        with Vertical():
            for key, label, hint, low, high in self.FIELDS:
                yield Static(f"[bold]{label}[/] [ansi_bright_black]{hint} ({low}–{high})[/]")
                yield Input(str(self.current[key]), id=key, type="integer")
            yield Button("save", id="save", variant="primary")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self._save()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._save()

    def _save(self) -> None:
        chosen: dict[str, int] = {}
        for key, label, _, low, high in self.FIELDS:
            try:
                value = int(self.query_one(f"#{key}", Input).value)
            except ValueError:
                value = 0
            if not low <= value <= high:
                self.notify(f"{label} must be {low}–{high}", severity="error")
                return
            chosen[key] = value
        self.dismiss(chosen)


class Player(App[None]):
    """Watch the solver play, and stop it whenever you like."""

    TITLE = "auto-2048"
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    HeaderIcon { display: none; }
    #left { width: 31; padding: 1 1; }
    #board { padding: 0; height: auto; }
    #right { width: 1fr; padding: 1 2; }
    #status { height: 1; }
    #scores { padding-bottom: 1; }
    RichLog { height: 1fr; border: round ansi_bright_black; }
    """
    BINDINGS = [
        Binding("space", "pause", "pause · resume"),
        Binding("s", "swap", "solver"),
        Binding("d", "device", "device"),
        Binding("w", "weights", "weights"),
        Binding("r", "recognize", "read board"),
        Binding("t", "settings", "settings"),
        Binding("y", "restart", "new game"),
        Binding("q", "leave", "quit"),
    ]

    def __init__(self, config: Path | None = None) -> None:
        super().__init__()
        self.config_file = settings.path(config)
        self.config = settings.load(self.config_file)
        self.solver_name = self.config.solver if self.config.solver in SOLVERS else "expectimax"
        search = self.config.of(self.solver_name)
        self.depth, self.nodes = search.depth, search.nodes
        self.solver = SOLVERS[self.solver_name](depth=self.depth, nodes=self.nodes)
        self.serial: str | None = None
        self.paused = True
        self.game: Game | None = None
        self.started = time.monotonic()
        self.swipe_ms = self.config.swipe_ms
        self.settle_ms = self.config.settle_ms
        self.failed: str | None = None
        self.worker: Worker[None] | None = None
        self.restart = threading.Event()
        self.recognize = threading.Event()
        self.stopped = False

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Horizontal():
            with Vertical(id="left"):
                yield Static(id="board")
            with Vertical(id="right"):
                yield Static(id="status")
                yield Static(id="scores")
                yield RichLog(id="log", markup=True, wrap=True)
        yield Footer()

    def on_mount(self) -> None:
        self.theme = THEME
        self._status()
        self._say("paused: space starts, r reads the board, s swaps solver, t swipe ms, y new game, q quits")
        self._pick_device()

    def _pick_device(self) -> None:
        """Drive the only attached device; ask when there is a choice."""
        devices = adb.devices()
        if not devices:
            self._fail("no device attached: plug the phone in, or press d to connect one")
        elif len(devices) == 1:
            self._device_chosen(devices[0].serial)
        else:
            self.action_device()

    def on_unmount(self) -> None:
        self.stopped = True

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """`y` means nothing before game over: 重置 is not on the screen until then."""
        if action == "restart":
            return bool(self.game is not None and self.game.over)
        return True

    # -- keys ---------------------------------------------------------------

    def action_pause(self) -> None:
        self.paused = not self.paused
        self._say("[ansi_yellow]paused[/]" if self.paused else "[ansi_green]running[/]")
        self._status()
        if self.game is not None:
            self._view(self.game)

    def action_swap(self) -> None:
        """The next solver, with the search settings saved for it."""
        names = list(SOLVERS)
        self.solver_name = names[(names.index(self.solver_name) + 1) % len(names)]
        search = self.config.of(self.solver_name)
        self.depth, self.nodes = search.depth, search.nodes
        self.solver = SOLVERS[self.solver_name](depth=self.depth, nodes=self.nodes)
        self._say(f"solver [bold]{self.solver_name}[/]")
        self._remember()
        self._status()
        if self.game is not None:
            self._view(self.game)

    def action_restart(self) -> None:
        if self.game is not None and not self.game.over:
            self._say("[ansi_yellow]重置 only appears at game over[/]")
            return
        self.restart.set()

    def action_leave(self) -> None:
        self.stopped = True
        self.exit()

    def action_recognize(self) -> None:
        """Read the board again, from whatever the screen shows now."""
        self.recognize.set()
        self._say("reading the board…")
        self._status()

    def action_settings(self) -> None:
        self.push_screen(
            SettingsScreen(
                {"swipe": self.swipe_ms, "settle": self.settle_ms, "depth": self.depth, "nodes": self.nodes}
            ),
            self._settings_chosen,
        )

    def _settings_chosen(self, chosen: dict[str, int] | None) -> None:
        if chosen is None:
            return
        self.swipe_ms, self.settle_ms = chosen["swipe"], chosen["settle"]
        self.depth, self.nodes = chosen["depth"], chosen["nodes"]
        self.solver.depth, self.solver.nodes = self.depth, self.nodes
        if self.game is not None:
            self.game.swipe_ms, self.game.settle_ms = self.swipe_ms, self.settle_ms
        self._say(
            f"swipe [bold]{self.swipe_ms} ms[/] · settle [bold]{self.settle_ms} ms[/] · "
            f"[bold]{self.solver_name}[/] {self.depth} plies / {self.nodes} nodes"
        )
        self._remember()
        self._status()

    def action_device(self) -> None:
        self.push_screen(DeviceScreen(), self._device_chosen)

    def action_weights(self) -> None:
        """Fetch the published network; `learned` appears once it has landed."""
        self._say(f"downloading [bold]{self.weights_url}[/]")
        self.run_worker(self._download, thread=True, group="download", exclusive=True)

    @property
    def weights_url(self) -> str:
        return self.config.weights_url or learn.WEIGHTS_URL

    def _download(self) -> None:
        try:
            size = learn.download(url=self.weights_url)
        except RuntimeError as exc:
            self._tell(f"[ansi_red]{exc}[/]")
            return
        register()
        self._tell(f"[ansi_green]weights ready[/] ({size / 1e6:.1f} MB) — [bold]s[/] now offers learned")
        self._tell_ui(self._status)

    def _device_chosen(self, serial: str | None) -> None:
        if serial is None:
            return
        try:
            adb.use(serial)
        except RuntimeError as exc:
            self._say(f"[ansi_red]{exc}[/]")
            return
        self.serial = serial
        self._remember()
        self._say(f"device [bold]{serial}[/]")
        self._status()
        if self.worker is None or self.worker.is_finished:
            self.worker = self.run_worker(self._play, thread=True, exclusive=True)
        else:
            self.recognize.set()

    # -- the move loop (worker thread) --------------------------------------

    def _play(self) -> None:
        try:
            adb.use(self.serial)
        except RuntimeError as exc:
            self._fail(f"no device: {exc}")
            return
        game: Game | None = None
        while not self.stopped:
            if self.failed is not None and not self.recognize.is_set():
                time.sleep(0.1)  # nothing to drive until `r` asks for a new read
                continue
            if game is None or self.recognize.is_set():
                self.recognize.clear()
                try:
                    game = Game(swipe_ms=self.swipe_ms, settle_ms=self.settle_ms)
                except RuntimeError as exc:
                    self._fail(f"cannot read the board: {exc}")
                    continue
                self.failed = None
                self.game = game
                self.started = time.monotonic()
                self._tell("[ansi_green]board read[/]")
                self._tell_ui(partial(self._view, game))
            if self.restart.is_set():
                self.restart.clear()
                try:
                    play.new_game()
                except RuntimeError as exc:
                    self._tell(f"[ansi_yellow]{exc}[/]")
                    continue
                game = self.game = Game(swipe_ms=self.swipe_ms, settle_ms=self.settle_ms)
                self.started = time.monotonic()
                self.paused = False
                self._tell("[ansi_green]new game[/]")
            if self.paused:
                time.sleep(0.1)
                continue
            if game.over:
                self.paused = True
                final = self._screen_score()
                self._tell(f"[ansi_red]game over[/] score {game.score}, screen reads {final}")
                self._tell(str(game.board))
                self._tell("[ansi_green]y[/] starts the next game")
                continue
            before = game.score
            try:
                direction = game.step(self.solver)
            except RuntimeError as exc:  # the screen stopped being readable
                self._fail(str(exc))
                continue
            if direction is None:
                continue  # `over` reports it on the next pass
            mark = "[ansi_yellow]![/] " if game.mismatch else ""
            self._tell(
                f"{mark}{BAR}{game.moves:4d}[/] {ARROWS[direction]} "
                f"{BAR}+{game.score - before:<4d}[/] score {game.score}   max {game.best}"
            )
            self._tell_ui(partial(self._view, game))

    def _remember(self) -> None:
        """Write the settings that changed, so the next run starts the same."""
        self.config.solver = self.solver_name
        self.config.swipe_ms = self.swipe_ms
        self.config.settle_ms = self.settle_ms
        self.config.search[self.solver_name] = settings.Search(depth=self.depth, nodes=self.nodes)
        settings.save(self.config, self.config_file)

    def _screen_score(self) -> int | None:
        try:
            return play.screen_score()
        except RuntimeError:
            return None

    def _fail(self, why: str) -> None:
        """Stop on a read that cannot be trusted, until `r` reads the board again."""
        logger.warning("%s", why)
        self.failed = why
        self.paused = True
        self._tell(f"[ansi_red]{why}[/]  ([bold]r[/] reads the board again)")
        self._tell_ui(self._status)

    # -- drawing ------------------------------------------------------------

    def _view(self, game: Game, screen_score: int | None = None) -> None:
        self.query_one("#board", Static).update(board_text(game.board))
        self.query_one("#scores", Static).update(stats_text(game, self.started, screen_score))
        self._status()

    def _status(self) -> None:
        if adb.current is None:
            state = "[ansi_red]● no device[/]"
        elif self.failed is not None:
            state = "[ansi_red]● cannot read the board[/]"
        elif self.game is not None and self.game.over:
            state = "[ansi_red]● game over[/]"
        elif self.paused:
            state = "[ansi_yellow]● paused[/]"
        else:
            state = "[ansi_green]● running[/]"
        device = adb.current.serial if adb.current is not None else "no device"
        nodes = f" · {self.nodes} nodes"
        self.sub_title = f"{device} · {self.solver_name}{nodes} · swipe {self.swipe_ms}ms"
        self.query_one("#status", Static).update(state)
        self.refresh_bindings()

    def _say(self, line: str) -> None:
        self.query_one("#log", RichLog).write(line)

    # -- crossing threads ---------------------------------------------------

    def _tell(self, line: str) -> None:
        self._tell_ui(partial(self._say, line))

    def _tell_ui(self, call: Callable[[], None]) -> None:
        with contextlib.suppress(RuntimeError):  # the app is closing
            self.call_from_thread(call)
