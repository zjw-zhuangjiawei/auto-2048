"""Learn the evaluation function instead of hand-writing it.

Follows Wang & Matsuzaki, "Refining evaluation functions for game 2048 by
extended temporal difference learning" (IEEE Trans. Games 2026), method TDA-full:
the function scores *afterstates* (the board after our move, before the game
spawns a tile), and a training target averages the best one-ply value over every
tile the game could spawn — enumerating them instead of sampling one, which cuts
the variance that stalls plain TD-afterstate.

The function is an N-tuple network: twelve windows of six cells, each with its own
table of weights indexed by the tiles under that window.  Training is self-play,
with a batch of games advanced together as arrays of packed boards; the scalar
rules above stay as the reference the tests hold the batch to.

    uv run python -m auto_2048.learn --actions 100000000 --batch 1024

Boards inside this module are one int: 16 nibbles holding log2 tile values,
cell (r, c) at bit 4 * (4*r + c).  That keeps a value lookup to a few shifts; the
`Board` class stays the readable type for the rest of the package.
"""

import argparse
import hashlib
import json
import logging
import time
import zlib
from array import array
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast
from urllib.request import urlopen
from xml.etree.ElementTree import fromstring

import numpy as np
import platformdirs
from numpy.typing import NDArray

from auto_2048 import log
from auto_2048.board import SIZE, Board, Direction
from auto_2048.config import APP

# Named, not `__name__`: `python -m auto_2048.learn` runs this file as `__main__`,
# which is not under the `auto_2048` logger and would drop the messages.
logger = logging.getLogger("auto_2048.learn")


# Twelve windows over the board, six 2x3 and six 3x2, in row-major cell order.
PATTERNS = tuple(
    tuple((r + dr, c + dc) for dr in range(h) for dc in range(w))
    for h, w in ((2, 3), (3, 2))
    for r in range(SIZE - h + 1)
    for c in range(SIZE - w + 1)
)
DEFAULT_WEIGHTS = Path(platformdirs.user_data_dir(APP)) / "weights.bin"
REPO = "zjw-zhuangjiawei/auto-2048"
ATOM = f"https://github.com/{REPO}/releases.atom"
TAG_LINK = "/releases/tag/"
ATOM_NS = "http://www.w3.org/2005/Atom"
# The weights live in their own tag namespace, so a new network does not need a
# code release: `weights-2026-12-12.1602` and its date order the releases.
WEIGHTS_TAG = "weights-"
SLOTS = 16
WIDTH = SLOTS**6
CELLS = SIZE * SIZE
SHIFTS = tuple(tuple(4 * (4 * r + c) for r, c in pattern) for pattern in PATTERNS)

# A batch of packed boards, one int64 per game; a batch of scores or deltas; a
# batch of row words, one uint16 per row; a batch of yes/no answers.
Ints = NDArray[np.int64]
Floats = NDArray[np.float32]
Words = NDArray[np.uint16]
Mask = NDArray[np.bool_]


def _row_tables() -> tuple[array[int], array[int], array[int]]:
    """For every 16-bit row: the row after sliding left, its gain, its reversal."""
    slid, gain, flip = array("H", bytes(2 * 65536)), array("I", bytes(4 * 65536)), array("H", bytes(2 * 65536))
    for row in range(65536):
        cells = [(row >> (4 * i)) & 15 for i in range(SIZE)]
        flip[row] = cells[0] << 12 | cells[1] << 8 | cells[2] << 4 | cells[3]
        merged, points, i = [], 0, 0
        cells = [v for v in cells if v]
        while i < len(cells):
            if i + 1 < len(cells) and cells[i] == cells[i + 1]:
                merged.append(cells[i] + 1)
                points += 1 << cells[i] + 1
                i += 2
            else:
                merged.append(cells[i])
                i += 1
        merged += [0] * (SIZE - len(merged))
        slid[row] = merged[0] | merged[1] << 4 | merged[2] << 8 | merged[3] << 12
        gain[row] = points
    return slid, gain, flip


SLID, GAIN, FLIP = _row_tables()
# The same three tables as numpy views: a batch slides a whole array of rows
# through them at once.
SLID_NP = np.frombuffer(SLID, np.uint16)
GAIN_NP = np.frombuffer(GAIN, np.uint32).astype(np.int64)
FLIP_NP = np.frombuffer(FLIP, np.uint16)
CELL_SHIFTS = np.arange(CELLS) * 4
ROW_SHIFTS = np.arange(SIZE) * 16
_SWAPS = tuple((4 * r + c, 4 * c + r) for r in range(SIZE) for c in range(r + 1, SIZE))


def moves(board: int) -> dict[Direction, tuple[int, int]]:
    """Every direction that changes the board, with the points it scores."""
    out: dict[Direction, tuple[int, int]] = {}

    def rows_toward_left(mirror: bool) -> tuple[int, int]:
        moved = points = 0
        for r in range(SIZE):
            row = (board >> 16 * r) & 0xFFFF
            if mirror:
                row = FLIP[row]
            slid = SLID[row]
            moved |= (FLIP[slid] if mirror else slid) << 16 * r
            points += GAIN[row]
        return moved, points

    def columns(down: bool) -> tuple[int, int]:
        moved = points = 0
        for c in range(SIZE):
            column = sum(((board >> (16 * r + 4 * c)) & 15) << 4 * r for r in range(SIZE))
            if down:
                column = FLIP[column]
            slid = SLID[column]
            if down:
                slid = FLIP[slid]
            for r in range(SIZE):
                moved |= ((slid >> 4 * r) & 15) << (16 * r + 4 * c)
            points += GAIN[column]
        return moved, points

    slid: tuple[tuple[Direction, tuple[int, int]], ...] = (
        ("left", rows_toward_left(False)),
        ("right", rows_toward_left(True)),
        ("up", columns(False)),
        ("down", columns(True)),
    )
    for direction, (moved, points) in slid:
        if moved != board:
            out[direction] = (moved, points)
    return out


def empties(board: int) -> list[int]:
    """The bit positions of the empty cells."""
    return [4 * i for i in range(SIZE * SIZE) if not (board >> 4 * i) & 15]


def spawn(board: int, shift: int, tile: int) -> int:
    """The board with `tile` in the cell at `shift` bits."""
    return board | (tile.bit_length() - 1) << shift


def from_board(board: Board) -> int:
    """A `Board` as the int this module searches."""
    packed = 0
    for r in range(SIZE):
        for c in range(SIZE):
            tile = board.rows[r][c]
            if tile:
                packed |= (tile.bit_length() - 1) << 4 * (4 * r + c)
    return packed


def to_board(packed: int) -> Board:
    """The int as a `Board`, for tests and for the rest of the package."""
    rows = []
    for r in range(SIZE):
        row = []
        for c in range(SIZE):
            log2 = packed >> 4 * (4 * r + c) & 15
            row.append(1 << log2 if log2 else 0)
        rows.append(row)
    return Board(rows)


class Net:
    """The value of an afterstate: the sum of the weights of its twelve windows."""

    def __init__(self, tables: list[array[float]] | None = None) -> None:
        self.tables: list[array[float]] = (
            tables if tables is not None else [array("f", bytes(4 * WIDTH)) for _ in PATTERNS]
        )

    def slots(self, board: int, pattern: int) -> int:
        """One table's index: the six tiles under the pattern, four bits each."""
        i = 0
        for shift in SHIFTS[pattern]:
            i = i << 4 | (board >> shift) & 15
        return i

    def value(self, board: int) -> float:
        """The board's score; a sum, so a table is one lookup per window."""
        total = 0.0
        for pattern, table in enumerate(self.tables):
            total += table[self.slots(board, pattern)]
        return total

    def learn(self, board: int, delta: float) -> None:
        """Move every window's weight for this board by the TD error."""
        for pattern, table in enumerate(self.tables):
            table[self.slots(board, pattern)] += delta

    def save(self, path: Path) -> None:
        """Pickle-free: the tables, zlib'd, next to a small JSON header."""
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = b"".join(table.tobytes() for table in self.tables)
        staged = path.with_name(path.name + ".tmp")
        # Level 1 rather than 6: the tables are mostly zeros and a save lands every
        # few hundred moves, so the time matters more than the last few MB.
        staged.write_bytes(zlib.compress(raw, 1))
        staged.replace(path)  # a reader never sees half a file
        path.with_suffix(".json").write_text(json.dumps({"slots": SLOTS, "patterns": PATTERNS}))

    @classmethod
    def load(cls, path: Path) -> Net:
        raw = zlib.decompress(path.read_bytes())
        return cls([array("f", raw[i * 4 * WIDTH : (i + 1) * 4 * WIDTH]) for i in range(len(PATTERNS))])


def feed_tags(feed: bytes) -> list[str]:
    """The release tags an Atom feed lists, newest first."""
    entries = fromstring(feed)
    tags = []
    for link in entries.iter(f"{{{ATOM_NS}}}link"):
        href = link.get("href", "")
        if TAG_LINK in href:
            tags.append(href.split(TAG_LINK, 1)[1])
    return tags


def latest_tag() -> str:
    """The tag of the newest weights release, read from the releases feed.

    The REST API answers 403 for anyone sharing an IP with sixty other
    unauthenticated callers; the feed has no such limit and needs no token.
    """
    try:
        with urlopen(ATOM, timeout=60) as response:
            return newest_weights_tag(feed_tags(response.read()))
    except (OSError, ValueError) as exc:  # a malformed feed is a ValueError
        raise RuntimeError(f"could not read {ATOM}: {exc}") from exc


def newest_weights_tag(tags: list[str]) -> str:
    """The first `weights-*` tag, the feed being newest first."""
    found = [tag for tag in tags if tag.startswith(WEIGHTS_TAG)]
    if not found:
        raise RuntimeError(f"{REPO} has no {WEIGHTS_TAG}* release")
    return found[0]


def weights_url(tag: str | None = None) -> str:
    """The download URL of one weights release, the newest by default."""
    return f"https://github.com/{REPO}/releases/download/{tag or latest_tag()}/weights.bin"


def published_sha256(url: str) -> str | None:
    """The checksum a release publishes beside a file, when it publishes one."""
    try:
        with urlopen(url + ".sha256", timeout=60) as response:
            return response.read().split()[0].decode()
    except OSError, ValueError, IndexError:
        return None


def download(path: Path | None = None, url: str | None = None) -> int:
    """Fetch the published weights into `path`; returns the bytes written."""
    url = url or weights_url()
    target = Path(path or DEFAULT_WEIGHTS)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urlopen(url, timeout=60) as response:
            data = response.read()
    except (OSError, ValueError) as exc:  # HTTPError and URLError are both OSErrors
        raise RuntimeError(f"could not download {url}: {exc}") from exc
    expected = published_sha256(url)
    if expected is not None and hashlib.sha256(data).hexdigest() != expected:
        raise RuntimeError(f"{url} does not match the published sha256")
    try:
        raw = zlib.decompress(data)
    except zlib.error as exc:
        raise RuntimeError(f"{url} is not a weights file") from exc
    if len(raw) != len(PATTERNS) * 4 * WIDTH:
        raise RuntimeError(f"{url} is not a weights file")
    staged = target.with_name(target.name + ".tmp")
    staged.write_bytes(data)
    staged.replace(target)  # a reader never sees half a file
    return len(data)


def best(board: int, net: Net) -> tuple[Direction, int, int] | None:
    """The move with the best reward plus afterstate value, or None if stuck."""
    choice: tuple[float, Direction, int, int] | None = None
    for direction, (after, gained) in moves(board).items():
        score = gained + net.value(after)
        if choice is None or score > choice[0]:
            choice = (score, direction, after, gained)
    return None if choice is None else choice[1:]


def target(after: int, net: Net) -> float:
    """TDA-full: the value we train `after` toward.

    The average, over every tile the game can spawn, of the best reward plus
    value of the afterstate that the resulting position leads to.
    """
    if not (cells := empties(after)):
        move = best(after, net)  # a full board: no spawn, the next move is forced
        return 0.0 if move is None else move[2] + net.value(move[1])
    share = 1.0 / len(cells)
    total = 0.0
    for shift in cells:
        for tile, chance in ((2, 0.9), (4, 0.1)):
            move = best(spawn(after, shift, tile), net)
            total += chance * share * (0.0 if move is None else move[2] + net.value(move[1]))
    return total


def transpose(boards: Ints) -> Ints:
    """A batch of nibble boards with (r, c) and (c, r) swapped."""
    for i, j in _SWAPS:
        x = ((boards >> 4 * i) ^ (boards >> 4 * j)) & 0xF
        boards = boards ^ (x << 4 * i) ^ (x << 4 * j)
    return boards


def _slide(boards: Ints, mirror: bool) -> tuple[Ints, Ints]:
    rows = ((boards[:, None] >> ROW_SHIFTS) & 0xFFFF).astype(np.uint16)
    if mirror:
        rows = FLIP_NP[rows]
    slid = SLID_NP[rows]
    packed = np.bitwise_or.reduce((FLIP_NP[slid] if mirror else slid).astype(np.int64) << ROW_SHIFTS, 1)
    return packed, GAIN_NP[rows].sum(1)


def left(boards: Ints) -> tuple[Ints, Ints]:
    """Slide every row toward column 0."""
    return _slide(boards, False)


def right(boards: Ints) -> tuple[Ints, Ints]:
    """Slide every row toward the last column."""
    return _slide(boards, True)


def up(boards: Ints) -> tuple[Ints, Ints]:
    """Slide every column toward row 0."""
    moved, gained = left(transpose(boards))
    return transpose(moved), gained


def down(boards: Ints) -> tuple[Ints, Ints]:
    """Slide every column toward the last row."""
    moved, gained = right(transpose(boards))
    return transpose(moved), gained


MOVES: tuple[Callable[[Ints], tuple[Ints, Ints]], ...] = (left, right, up, down)


class Batch:
    """A batch of games and the weight tables they share."""

    def __init__(self, size: int = 1024, seed: int = 0, weights: list[Floats] | None = None) -> None:
        self.size = size
        self.weights: list[Floats] = weights if weights is not None else [np.zeros(WIDTH, np.float32) for _ in PATTERNS]
        self.boards = np.zeros(size, np.int64)
        self.scores = np.zeros(size, np.int64)
        self.games = 0
        self.rng = np.random.default_rng(seed)
        self.start()

    @classmethod
    def from_net(cls, net: Net, size: int = 1024, seed: int = 0) -> Batch:
        """Start from the scalar trainer's tables, for tests and for resuming."""
        return cls(size, seed, [np.frombuffer(table, np.float32).copy() for table in net.tables])

    def to_net(self) -> Net:
        net = Net()
        for table, weights in zip(net.tables, self.weights, strict=True):
            table[:] = array("f", weights.astype(np.float32).tobytes())
        return net

    def slots(self, boards: Ints, pattern: int) -> Ints:
        """One table's index per board: its six tiles, four bits each."""
        index = np.zeros_like(boards)
        last = len(SHIFTS[pattern]) - 1
        for k, shift in enumerate(SHIFTS[pattern]):
            index |= ((boards >> shift) & 0xF) << 4 * (last - k)  # Net.slots reads the first cell as the high nibble
        return index

    def value(self, boards: Ints) -> Floats:
        """The sum of the twelve tables' weights for each board."""
        total = np.zeros(boards.shape[0], np.float32)
        for pattern, table in enumerate(self.weights):
            total += table[self.slots(boards, pattern)]
        return total

    def learn(self, boards: Ints, delta: Floats) -> None:
        """Move each window's weight by the mean TD error of the batch.

        Boards in a batch share many windows, and a plain scatter-add would apply
        the step once per board, so a common window would jump by a hundred times
        the step size and the tables diverge.  Averaging the deltas keeps the
        step a step.
        """
        for pattern, table in enumerate(self.weights):
            index = self.slots(boards, pattern)
            slot, inverse = np.unique(index, return_inverse=True)
            sums = np.bincount(inverse, weights=delta.astype(np.float64))
            table[slot] += (sums / np.bincount(inverse)).astype(np.float32)

    def empties(self, boards: Ints) -> Mask:
        return cast(Mask, ((boards[:, None] >> CELL_SHIFTS) & 0xF) == 0)

    def spawn(self, boards: Ints, log2: Ints | None = None) -> Ints:
        """Put a tile in a random empty cell of every board."""
        empty = self.empties(boards)
        pick = self.rng.random(boards.shape[0]) * np.maximum(empty.sum(1), 1)
        where = np.argmax(np.cumsum(empty, 1) > pick[:, None], 1)
        if log2 is None:
            roll = np.asarray(self.rng.random(boards.shape[0]), np.float32)
            log2 = np.where(roll < 0.1, 2, 1).astype(np.int64)
        return boards | (log2 << CELL_SHIFTS[where])

    def start(self, which: Ints | None = None) -> None:
        """A fresh board for `which`, seeded with one to eight tiles — later stages too."""
        which = np.arange(self.size) if which is None else which
        boards = np.zeros(which.shape[0], np.int64)
        seeded = self.rng.integers(1, 9, which.shape[0])
        for k in range(8):
            todo = seeded > k
            boards[todo] = self.spawn(boards[todo])
        self.boards[which] = boards
        self.scores[which] = 0

    def best(self, boards: Ints) -> tuple[Ints, Ints]:
        """The best move per board: its afterstate and its points (-1 when stuck)."""
        after = np.full(boards.shape[0], -1, np.int64)
        gained = np.zeros(boards.shape[0], np.int64)
        score = np.full(boards.shape[0], -np.inf)
        for move in MOVES:
            moved, points = move(boards)
            worth = np.where(moved != boards, points + self.value(moved), -np.inf)
            better = worth > score
            score = np.where(better, worth, score)
            after = np.where(better, moved, after)
            gained = np.where(better, points, gained)
        return after, gained

    def target(self, boards: Ints) -> Floats:
        """TDA-full: the average, over every spawn, of the best one-ply value."""
        rows, cells = np.nonzero(self.empties(boards))
        total: Floats = np.zeros(boards.shape[0], np.float32)
        count = np.bincount(rows, minlength=boards.shape[0])
        for log2, chance in ((1, 0.9), (2, 0.1)):
            after, gained = self.best(boards[rows] | (log2 << CELL_SHIFTS[cells]))
            worth = np.where(after >= 0, gained + self.value(np.maximum(after, 0)), 0.0)
            total += chance * np.bincount(rows, weights=worth, minlength=boards.shape[0])
        total = np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)
        stuck = count == 0  # a full board: no spawn, the next move is forced
        if stuck.any():
            after, gained = self.best(boards[stuck])
            total[stuck] = np.where(after >= 0, gained + self.value(np.maximum(after, 0)), 0.0)
        return total

    def step(self, alpha: float) -> int:
        """One move for the whole batch; returns how many actions it was worth."""
        after, gained = self.best(self.boards)
        live = np.flatnonzero(after >= 0)
        if live.size < self.size:
            self.games += self.size - live.size
            self.start(np.setdiff1d(np.arange(self.size), live))
        after, gained = after[live], gained[live]
        delta = alpha * (self.target(after) - self.value(after))
        self.learn(after, delta.astype(np.float32))
        self.scores[live] += gained
        self.boards[live] = self.spawn(after)
        full = ~self.empties(self.boards[live]).any(1)
        if full.any():
            self.games += int(full.sum())
            self.start(live[full])
        return int(live.size)

    def evaluate(self, games: int = 3) -> tuple[float, int]:
        """Mean score and biggest tile over greedy games, for the log."""
        boards = np.array([self._started() for _ in range(games)], np.int64)
        scores = np.zeros(games, np.int64)
        while (after := self.best(boards))[0].max() >= 0:
            live = after[0] >= 0
            scores[live] += after[1][live]
            boards[live] = self.spawn(after[0][live])
        highest = int(((boards[:, None] >> CELL_SHIFTS) & 0xF).max())
        return float(scores.mean()), 1 << max(highest, 1)

    def _started(self) -> int:
        board = np.zeros(1, np.int64)
        for _ in range(int(self.rng.integers(1, 9))):
            board = self.spawn(board)
        return int(board[0])

    def run(
        self,
        actions: int,
        alpha: float,
        report: int,
        games: int = 3,
        out: Path | None = None,
    ) -> int:
        """Train until `actions` moves have been learned from, reporting as it goes."""
        done, started, calls = 0, time.perf_counter(), 0
        while done < actions:
            done += self.step(alpha)
            if done >= (calls + 1) * report:
                calls += 1
                score, tile = self.evaluate(games)
                if out is not None:
                    self.save(out)
                logger.info(
                    "%13d actions %7.0f/s greedy %.0f tile %d %d games",
                    done,
                    done / (time.perf_counter() - started),
                    score,
                    tile,
                    self.games,
                )
        if out is not None:
            self.save(out)
        return done

    def save(self, path: Path) -> None:
        raw = b"".join(table.astype(np.float32).tobytes() for table in self.weights)
        staged = path.with_name(path.name + ".tmp")
        staged.write_bytes(zlib.compress(raw, 6))
        staged.replace(path)  # a reader never sees half a file
        path.with_suffix(".json").write_text(json.dumps({"slots": SLOTS, "patterns": PATTERNS}))


class Options(argparse.Namespace):
    """What `python -m auto_2048.learn` asks for."""

    actions: int
    alpha: float
    seed: int
    batch: int
    report: int
    games: int
    out: Path
    resume: Path | None


def main(argv: Sequence[str] | None = None) -> int:
    log.setup(name="learn", stream=True)
    parser = argparse.ArgumentParser(description="Train the 2048 evaluation function.")
    parser.add_argument("--actions", type=int, default=100_000_000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--report", type=int, default=1_000_000)
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--resume", type=Path, default=None, help="start from the weights at this path")
    args = Options()
    parser.parse_args(argv, namespace=args)

    if args.resume is not None:
        logger.info("resumed %s", args.resume)
        batch = Batch.from_net(Net.load(args.resume), args.batch, args.seed)
    else:
        batch = Batch(args.batch, args.seed)
    batch.run(args.actions, args.alpha, args.report, args.games, args.out)
    logger.info("wrote %s (%d MB)", args.out, args.out.stat().st_size // 1_000_000)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
