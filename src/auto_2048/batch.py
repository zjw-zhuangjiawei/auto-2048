"""The same TDA-full training as `learn`, with the games played as arrays.

`learn` advances one game at a time and spends most of its time in the
interpreter, which caps it at a few thousand actions a second.  Here a batch of
games advances together, so the same work becomes a handful of numpy calls and
the interpreter cost is amortised over the whole batch.  The game rules come
from the tables `learn` already builds (`SLID`, `GAIN`, `FLIP`), so the two agree
board for board and share the weights file.

    uv run python -m auto_2048.batch --actions 100000000 --batch 1024

Single-threaded numpy on purpose: the work is random gathers from a 537 MB
table, which a core does at a few hundred million a second.  A GPU would not pay
for the copies.
"""

import argparse
import json
import time
import zlib
from array import array
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from auto_2048 import learn, log
from auto_2048.board import SIZE
from auto_2048.learn import Net

# A batch of packed boards, one int64 per game.
Ints = NDArray[np.int64]
# A batch of scores or deltas.
Floats = NDArray[np.float32]
# A batch of row words, one uint16 per row.
Words = NDArray[np.uint16]
# A batch of yes/no answers, one per game.
Mask = NDArray[np.bool_]

CELLS = SIZE * SIZE
WIDTH = learn.WIDTH
PATTERNS = learn.PATTERNS

SLID = np.frombuffer(learn.SLID, np.uint16)
GAIN = np.frombuffer(learn.GAIN, np.uint32).astype(np.int64)
FLIP = np.frombuffer(learn.FLIP, np.uint16)

CELL_SHIFTS = np.arange(CELLS) * 4
ROW_SHIFTS = np.arange(SIZE) * 16
PATTERN_SHIFTS = tuple(tuple(4 * (4 * r + c) for r, c in pattern) for pattern in PATTERNS)
_SWAPS = tuple((4 * r + c, 4 * c + r) for r in range(SIZE) for c in range(r + 1, SIZE))


def transpose(boards: Ints) -> Ints:
    """A batch of nibble boards with (r, c) and (c, r) swapped."""
    for i, j in _SWAPS:
        x = ((boards >> 4 * i) ^ (boards >> 4 * j)) & 0xF
        boards = boards ^ (x << 4 * i) ^ (x << 4 * j)
    return boards


def _slide(boards: Ints, mirror: bool) -> tuple[Ints, Ints]:
    rows = ((boards[:, None] >> ROW_SHIFTS) & 0xFFFF).astype(np.uint16)
    if mirror:
        rows = FLIP[rows]
    slid = SLID[rows]
    packed = np.bitwise_or.reduce((FLIP[slid] if mirror else slid).astype(np.int64) << ROW_SHIFTS, 1)
    return packed, GAIN[rows].sum(1)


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
        net = learn.Net()
        for table, weights in zip(net.tables, self.weights, strict=True):
            table[:] = array("f", weights.astype(np.float32).tobytes())
        return net

    def slots(self, boards: Ints, pattern: int) -> Ints:
        """One table's index per board: its six tiles, four bits each."""
        index = np.zeros_like(boards)
        last = len(PATTERN_SHIFTS[pattern]) - 1
        for k, shift in enumerate(PATTERN_SHIFTS[pattern]):
            index |= ((boards >> shift) & 0xF) << 4 * (
                last - k
            )  # learn.Net.slots reads the first cell as the high nibble
        return index

    def value(self, boards: Ints) -> Floats:
        """The sum of the eight tables' weights for each board."""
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
                print(
                    f"{done:>13,} actions  {done / (time.perf_counter() - started):7.0f}/s  "
                    f"greedy {score:9.0f}  tile {tile:>6}  {self.games:6} games",
                    flush=True,
                )
        if out is not None:
            self.save(out)
        return done

    def save(self, path: Path) -> None:
        raw = b"".join(table.astype(np.float32).tobytes() for table in self.weights)
        staged = path.with_name(path.name + ".tmp")
        staged.write_bytes(zlib.compress(raw, 6))
        staged.replace(path)  # a reader never sees half a file
        path.with_suffix(".json").write_text(json.dumps({"slots": learn.SLOTS, "patterns": PATTERNS}))


class Options(argparse.Namespace):
    """What `python -m auto_2048.batch` asks for."""

    actions: int
    alpha: float
    seed: int
    batch: int
    report: int
    games: int
    out: Path


def main(argv: Sequence[str] | None = None) -> int:
    log.setup()
    parser = argparse.ArgumentParser(description="Train the 2048 evaluation function, batched.")
    parser.add_argument("--actions", type=int, default=100_000_000)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--report", type=int, default=1_000_000)
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--out", type=Path, default=learn.DEFAULT_WEIGHTS)
    args = Options()
    parser.parse_args(argv, namespace=args)

    batch = Batch(args.batch, args.seed)
    batch.run(args.actions, args.alpha, args.report, args.games, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size // 1_000_000} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
