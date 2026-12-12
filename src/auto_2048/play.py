"""Play a game on the phone: ask a solver, swipe, read the board back, repeat.

The grid located by `grid` does not move, so a swipe is the board's own
rectangle: start inside the edge opposite to the travel direction, end inside
the far edge, and the game reads it as a drag.  Every read waits for two
identical frames, because a frame taken mid-animation blends tile and gap
colours and cannot be read.

Score is the sum of the merges the chosen moves produce — the same number the
game shows, without reading the score text.
"""

import logging
import sys
import time
from typing import TextIO, TypedDict

from auto_2048 import adb, grid, panel
from auto_2048.board import EMPTY, SIZE, Board, Direction
from auto_2048.solver import Solver

DIRECTIONS: dict[Direction, tuple[int, int]] = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
}
SWIPE_MS = 120
SETTLE_MS = 120
SETTLE_TRIES = 8
logger = logging.getLogger(__name__)


def swipe(direction: Direction, duration_ms: int = SWIPE_MS) -> None:
    """Swipe the board in `direction` (grid.GRID must already be located)."""
    cells = grid.GRID
    if cells is None:
        raise RuntimeError("no grid yet: read a board before swiping")
    dx, dy = DIRECTIONS[direction]
    left, top = cells[0][0].x, cells[0][0].y
    right = cells[0][-1].x + cells[0][-1].w
    bottom = cells[-1][0].y + cells[-1][0].h
    # Two thirds of the board, centered: long enough to register, short enough to
    # stay inside the board.
    span_x, span_y = (right - left) // 3, (bottom - top) // 3
    cx, cy = (left + right) // 2, (top + bottom) // 2
    adb.swipe(
        (cx - dx * span_x, cy - dy * span_y),
        (cx + dx * span_x, cy + dy * span_y),
        duration_ms,
    )


def tap(where: grid.Box | tuple[int, int]) -> None:
    """Tap a box's centre, or a point."""
    if isinstance(where, grid.Box):
        adb.tap(where.x + where.w // 2, where.y + where.h // 2)
    else:
        adb.tap(*where)


def screen_score() -> int | None:
    """The score the game displays."""
    started = time.perf_counter()
    score = panel.score(adb.screenshot(), grid.GRID)
    logger.debug("score %s in %.0f ms", score, (time.perf_counter() - started) * 1000)
    return score


def settled(tries: int = SETTLE_TRIES, wait_ms: int = SETTLE_MS) -> Board:
    """Board from the first frame that repeats, so animations are not read."""
    previous: Board | None = None
    for _ in range(tries):
        time.sleep(wait_ms / 1000)
        try:
            board = grid.read_board(adb.screenshot())
        except RuntimeError:  # mid-animation frame: unreadable by design
            continue
        if board == previous:
            return board
        previous = board
    raise RuntimeError(f"board never settled in {tries} frames")


def read_board(tries: int = 2, wait_ms: int = SETTLE_MS) -> Board:
    """The settled board, waking the screen first if it has gone dark."""
    for _ in range(tries):
        try:
            return settled(wait_ms=wait_ms)
        except RuntimeError:
            adb.wake()
    raise RuntimeError("cannot read the board")


def new_game() -> Board:
    """Press 重置 and wait for the score to fall back to zero.

    The button only exists at game over: during play the right-hand one is
    菜单, so its absence is what refuses a reset in mid-game.
    """
    button = panel.label(adb.screenshot(), "重置")
    if button is None:
        raise RuntimeError("no 重置 on screen: the game is still playable")
    tap(button)
    for _ in range(SETTLE_TRIES):
        time.sleep(SETTLE_MS / 1000)
        if screen_score() == 0:
            return settled()
    raise RuntimeError("the score never fell back to zero")


def spawned(slid: Board, seen: Board) -> int | None:
    """The tile the game added after a slide, or None if the boards differ otherwise.

    A move adds exactly one 2 or 4, in a cell the slide left empty, so any other
    difference means the read is wrong, not that the game misbehaved.
    """
    changed = [(r, c) for r in range(SIZE) for c in range(SIZE) if slid[r, c] != seen[r, c]]
    if len(changed) != 1:
        return None
    r, c = changed[0]
    if slid[r, c] != EMPTY or seen[r, c] not in (2, 4):
        return None
    return seen[r, c]


class Game:
    """One game's progress, kept against the board the screen shows."""

    def __init__(
        self,
        board: Board | None = None,
        score: int = 0,
        swipe_ms: int = SWIPE_MS,
        settle_ms: int = SETTLE_MS,
    ) -> None:
        """`board=None` reads the live game, and starts from its displayed score."""
        self.board = read_board(wait_ms=settle_ms) if board is None else board
        # A game already in progress holds points the merges below will not repeat.
        self.score = score if board is not None else (screen_score() or 0)
        self.swipe_ms = swipe_ms
        self.settle_ms = settle_ms
        self.moves = 0
        self.spawns = {2: 0, 4: 0}
        self.mismatch = False

    @property
    def best(self) -> int:
        """The highest tile; tiles never shrink, so this is the game's peak."""
        return max(map(max, self.board.rows))

    @property
    def over(self) -> bool:
        """True once no direction changes the board."""
        return not self.board.moves()

    def step(self, solver: Solver) -> Direction | None:
        """One move; its direction, or None when the game is over."""
        direction = solver.choose(self.board)
        if direction is None:
            return None
        before = self.board
        slid, gained = self.board.move(direction)
        swipe(direction, self.swipe_ms)
        self.moves += 1
        seen = read_board(wait_ms=self.settle_ms)
        added = spawned(slid, seen)
        if seen != self.board:
            self.score += gained
        # A move spawns one tile when the slide left room; anything else is a bad read.
        if added in (2, 4):
            self.spawns[added] += 1
        self.mismatch = added is None and seen != slid and any(EMPTY in row for row in slid.rows)
        if added in (2, 4) and before != slid:
            observe = getattr(solver, "observe", None)
            if observe is not None:  # only a clean read is worth learning from
                observe(slid, seen)
        self.board = seen
        if self.mismatch:
            # The merges are the score only while every read is right; after a
            # break, take the game's own number instead of carrying the drift.
            resynced = screen_score()
            if resynced is not None:
                logger.warning("score %d -> %d after a broken read", self.score, resynced)
                self.score = resynced
        return direction


class Totals(TypedDict):
    """What `play` reports: the game's end state, as plain values."""

    moves: int
    score: int
    max_tile: int
    board: Board
    spawns: dict[int, int]


def play(solver: Solver, max_moves: int | None = None, out: TextIO | None = None) -> Totals:
    """Play until the game is over; returns the game's totals."""
    stream = out or sys.stdout
    game = Game()
    while max_moves is None or game.moves < max_moves:
        if game.over:
            print("game over", file=stream)
            break
        direction = game.step(solver)
        if direction is None:
            break
        print(
            f"{game.moves:4d} {direction:5s} score {game.score:6d} max {game.best}",
            file=stream,
            flush=True,
        )
        if game.mismatch:
            print("! the board read back differently", file=stream, flush=True)
    return Totals(
        moves=game.moves,
        score=game.score,
        max_tile=game.best,
        board=game.board,
        spawns=game.spawns,
    )
